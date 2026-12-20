"""Pluggable dense text embedders. No model weights are included in this package.

The paper used three public checkpoints:
  * Qwen/Qwen3-Embedding-0.6B at revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3
    (general dense hybrid score Q, 512-token limit, instruction prefix)
  * patentmechanics/anticipate-0.6b at revision db5648562d9cb7d9407ddc87e83c7f864b1851c0
    (patent-trained score A, 512-token limit, query prompt from checkpoint config)
  * Qwen/Qwen3-Embedding-8B at revision 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af
    (whole-claim and fragment retrieval, last-token pooling, 32768-token limit)

All three checkpoint cards carry the Apache-2.0 license. The Hugging Face backend
is optional; install the `hf` extra and accept each checkpoint's license upstream.
"""

from dataclasses import dataclass, field
from hashlib import sha256
import importlib
import json
import re

import numpy as np

from .passages import WHOLE_QUERY_PREFIX
from .retrieval import lexical_prefix

MODEL_PINS = {
    "q": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", 512),
    "a": ("patentmechanics/anticipate-0.6b", "db5648562d9cb7d9407ddc87e83c7f864b1851c0", 512),
    "e8b": ("Qwen/Qwen3-Embedding-8B", "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af", 32768),
}
HASH_DIM = 256
_HASH_TOKEN = re.compile(r"[^\W_]+")


class HashingEmbedder:
    """Deterministic offline embedder for smoke runs and tests (not the paper model)."""

    def __init__(self, dim: int = HASH_DIM):
        self.dim = dim
        self.query_prefix = WHOLE_QUERY_PREFIX

    def encode(self, texts):
        rows = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row_index, text in enumerate(texts):
            words = _HASH_TOKEN.findall((text or "").lower())
            features = [*words, *(f"{a} {b}" for a, b in zip(words, words[1:]))]
            for token in features:
                digest = sha256(token.encode("utf-8")).digest()
                column = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                rows[row_index, column] += sign
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        rows = rows / np.where(norms == 0, 1.0, norms)
        return rows.astype(np.float32)


@dataclass
class HuggingFaceEmbedder:
    """Last-token-pooled normalized encoder loaded from a public checkpoint."""

    tokenizer: object
    model: object
    max_length: int
    query_prefix: str = WHOLE_QUERY_PREFIX
    batch_size: int = 16
    torch: object = field(default=None, repr=False)

    @classmethod
    def load(cls, repo: str, revision: str, max_length: int = 512, *,
             device: str | None = None, cache_dir: str | None = None,
             local_files_only: bool = False, query_prefix: str | None = None,
             prompt_from_config: bool = False):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(
            repo, revision=revision, use_fast=True, padding_side="left", truncation_side="right",
            cache_dir=cache_dir, local_files_only=local_files_only, trust_remote_code=False,
        )
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        model = AutoModel.from_pretrained(
            repo, revision=revision, dtype=dtype, attn_implementation="sdpa",
            use_safetensors=True, cache_dir=cache_dir, local_files_only=local_files_only,
            trust_remote_code=False,
        ).to(device).eval()
        prefix = query_prefix
        if prompt_from_config and prefix is None:
            try:
                from transformers.utils import cached_file
                path = cached_file(repo, "config_sentence_transformers.json", revision=revision,
                                   cache_dir=cache_dir, local_files_only=local_files_only)
                prefix = json.loads(open(path, "rb").read())["prompts"]["query"]
            except Exception:
                prefix = WHOLE_QUERY_PREFIX
        embedder = cls(tokenizer, model, max_length, prefix or WHOLE_QUERY_PREFIX, torch=torch)
        embedder.device = device
        return embedder

    def clip_texts(self, texts):
        """Clip each text at 512 content tokens using tokenizer offsets."""
        clipped = []
        encodings = self.tokenizer(
            list(texts), add_special_tokens=False, return_offsets_mapping=True,
            truncation=False, verbose=False,
        )
        for text, offsets in zip(texts, encodings["offset_mapping"], strict=True):
            value, _ = lexical_prefix(text, offsets)
            clipped.append(value)
        return clipped

    def encode(self, texts):
        torch = self.torch
        texts = list(texts)
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            encoded = self.tokenizer(
                batch, add_special_tokens=True, padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                hidden = self.model(**encoded, use_cache=False).last_hidden_state
                mask = encoded["attention_mask"].bool()
                positions = torch.arange(hidden.shape[1], device=hidden.device).expand_as(mask)
                last = positions.masked_fill(~mask, -1).max(dim=1).values
                pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last].float()
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.append(normalized.cpu().numpy())
        return np.concatenate(vectors, axis=0) if vectors else np.zeros((0, 1), dtype=np.float32)


def load_embedders(spec: str = "hashing", *, device: str | None = None,
                   cache_dir: str | None = None, local_files_only: bool = False):
    """Return (q, anticipate, e8b) embedders.

    `spec` is "hashing", "huggingface", or "module:factory" where the factory
    takes keyword arguments device, cache_dir, local_files_only and returns the
    three-object tuple.
    """
    if spec == "hashing":
        return HashingEmbedder(), HashingEmbedder(), HashingEmbedder()
    if spec == "huggingface":
        q_repo, q_rev, q_limit = MODEL_PINS["q"]
        a_repo, a_rev, a_limit = MODEL_PINS["a"]
        e_repo, e_rev, e_limit = MODEL_PINS["e8b"]
        return (
            HuggingFaceEmbedder.load(q_repo, q_rev, q_limit, device=device, cache_dir=cache_dir,
                                     local_files_only=local_files_only),
            HuggingFaceEmbedder.load(a_repo, a_rev, a_limit, device=device, cache_dir=cache_dir,
                                     local_files_only=local_files_only, prompt_from_config=True),
            HuggingFaceEmbedder.load(e_repo, e_rev, e_limit, device=device, cache_dir=cache_dir,
                                     local_files_only=local_files_only),
        )
    if ":" in spec:
        module_name, factory_name = spec.split(":", 1)
        factory = getattr(importlib.import_module(module_name), factory_name)
        return factory(device=device, cache_dir=cache_dir, local_files_only=local_files_only)
    raise ValueError(f"unknown embedder specification: {spec}")
