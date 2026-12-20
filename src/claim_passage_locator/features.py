"""Candidate pool, retrieval features, matched lexical features and the predeclared lexical view."""

from collections import defaultdict
from dataclasses import dataclass
from math import log1p
import re
from statistics import fmean, pstdev

import numpy as np

from .passages import KINDS, locator_key, project_passages, s0_passages
from .retrieval import ordered

P_FEATURES = (
    "fusion_z", "fusion_log_rank", "top5_count", "top5_best_rank", "in_no_top5",
    "observed_cosine_or_min_fifth", "s0_member",
)

LEXICAL_FEATURES = (
    *(f"{scope}_{gram}_{metric}"
      for scope in ("passage", "first_64_passage_tokens")
      for gram in ("unigram", "bigram")
      for metric in ("intersection_count", "query_coverage", "passage_coverage", "jaccard")),
    "token_count", "log1p_token_count", "character_count", "log1p_character_count",
    "unique_token_count", "unique_token_fraction", "digit_containing_token_fraction",
    "exact_normalized_claim_substring", "is_abstract", "is_claim", "is_paragraph",
    "locator_number", "relative_locator_number", "first_10_percent", "first_50_percent",
    "numeric_locator_present",
)

TOKEN = re.compile(r"[^\W_]+")

PREDECLARED_STATS = (
    "shared", "candidate_coverage", "claim_coverage", "jaccard", "length", "unique_count",
    "first_shared_relative_position", "last_shared_relative_position",
)
PREDECLARED_VIEWS = ("unigram", "bigram", "trigram", "long_unigram")
PREDECLARED_FEATURES = tuple(
    f"{view}_{stat}" for view in PREDECLARED_VIEWS for stat in PREDECLARED_STATS
)
PREDECLARED_TOKENS = re.compile(r"[a-z0-9]+", re.ASCII)


def rank(values, tie_order=None):
    if tie_order is None:
        return np.argsort(-values, kind="stable")
    return tie_order[np.argsort(-values[tie_order], kind="stable")]


def z_normalize(values) -> tuple[float, ...]:
    """Normalize one scorer across the claim's full pool."""
    values = tuple(values)
    deviation = pstdev(values)
    if deviation == 0:
        return (0.0,) * len(values)
    average = fmean(values)
    return tuple((value - average) / deviation for value in values)


def _z(values):
    return np.asarray(z_normalize(tuple(map(float, values))))


def score_table(entries) -> dict:
    values = {tuple(loc): score for loc, score in entries}
    if len(values) != len(entries) or not np.isfinite(list(values.values())).all():
        raise ValueError("duplicated or non-finite passage scores")
    return values


def ranked(scores: dict) -> list:
    return sorted(scores, key=lambda item: (-scores[item], locator_key(item)))


@dataclass(frozen=True)
class Pool:
    locators: tuple
    scores: dict
    z: dict
    ranks: dict
    w4_bonus: np.ndarray

    def __len__(self):
        return len(self.locators)


def union_pool(h, e8b):
    """Keep the base ranking, then append the top 100 E8B locators."""
    return list(dict.fromkeys([*h, *ranked(e8b)[:100]]))


def candidate_pool(h100, e8b, s0):
    """Union of hybrid/fusion base, E8B top 100 and baseline locators in canonical order."""
    base = union_pool(h100, e8b)
    return base + sorted(set(s0).difference(base), key=locator_key)


def threshold_set(row, cutoff):
    """Locators with fragment cosine at or above `cutoff`; null abstract returns empty."""
    if row["s0_missing_abstract"]:
        return []
    return list(dict.fromkeys(
        tuple(loc) for entries in row["s0"] for loc, cosine in entries if cosine >= cutoff
    ))


def calibration_features(pool, arm):
    n = len(pool.locators)
    rank_signal = np.ones(n)
    if n > 1:
        rank_signal[pool.ranks[arm]] = 1 - np.log(np.arange(1, n + 1)) / np.log(n)
    return np.column_stack((pool.z[arm], rank_signal))


def top5_features(pool, feature_lists, s0):
    """Seven retrieval features from the five-list fragment observations."""
    occurrences = defaultdict(list)
    for entries in feature_lists:
        for rank_index, (loc, cosine) in enumerate(entries, 1):
            occurrences[tuple(loc)].append((rank_index, cosine))
    min_fifth = min((entries[4][1] for entries in feature_lists if len(entries) == 5), default=0.0)
    s0 = set(s0)
    values = []
    for loc in pool.locators:
        rows = occurrences.get(loc, ())
        values.append((
            len(rows),
            min((rank_index for rank_index, _ in rows), default=0),
            not rows,
            max((cosine for _, cosine in rows), default=min_fifth),
            loc in s0,
        ))
    return np.column_stack((calibration_features(pool, "BQA"), np.asarray(values, dtype=float)))


def tokens(text: str):
    return TOKEN.findall(text.lower())


def ngrams(values):
    return set(values), set(zip(values, values[1:]))


def ratio(a, b):
    return a / b if b else 0.0


def overlap(left, right):
    count = len(left & right)
    return count, ratio(count, len(left)), ratio(count, len(right)), ratio(count, len(left | right))


def lexical_features(claim, document, pool):
    """Matched 32-column lexical and positional view: 16 overlap, 8 style, 8 location."""
    texts, locators = project_passages(document)
    passages = {loc: texts[slot] for slot, loc in locators.items()}
    max_position = {kind: max((number or 0 for label, number in passages if label == kind), default=0)
                    for kind in KINDS}
    query = tokens(claim)
    query_grams = ngrams(query)
    normalized_claim = " " + " ".join(query) + " "
    rows = []
    for kind, number in pool:
        passage = passages[kind, number]
        words = tokens(passage)
        similarities = []
        for scope in (words, words[:64]):
            for a, b in zip(query_grams, ngrams(scope), strict=True):
                similarities.extend(overlap(a, b))
        n_words, n_chars, n_types = len(words), len(passage), len(set(words))
        style = (
            n_words, log1p(n_words), n_chars, log1p(n_chars), n_types, ratio(n_types, n_words),
            ratio(sum(any(char.isdigit() for char in word) for word in words), n_words),
            bool(query) and normalized_claim in (" " + " ".join(words) + " "),
        )
        relative = ratio(number or 0, max_position[kind])
        location = (
            *(kind == label for label in KINDS), number or 0, relative,
            number is not None and relative <= 0.1, number is not None and relative <= 0.5,
            number is not None,
        )
        rows.append((*similarities, *style, *location))
    return np.asarray(rows, dtype=float).reshape(len(pool), 32)


def token_views(text: str):
    words = PREDECLARED_TOKENS.findall(text.lower())
    return words, list(zip(words, words[1:])), list(zip(words, words[1:], words[2:])), [
        word for word in words if len(word) >= 7
    ]


def lexical_stats(tokens_view, claim):
    unique = set(tokens_view)
    shared = len(unique & claim)
    matching = [index for index, token in enumerate(tokens_view, 1) if token in claim]
    first, last = (matching[0] / len(tokens_view), matching[-1] / len(tokens_view)) if matching else (0, 0)
    return (shared, shared / max(len(unique), 1), shared / max(len(claim), 1),
            shared / max(len(unique | claim), 1), len(tokens_view), len(unique), first, last)


def predeclared_lexical_features(claim: str, document: dict, pool) -> np.ndarray:
    """Predeclared lexical view: eight statistics on four token views (no section or position)."""
    texts, locators = project_passages(document)
    by_locator = {locator: texts[key] for key, locator in locators.items()}
    claims = tuple(map(set, token_views(claim)))
    rows = [
        [value for candidate, claim_view in zip(token_views(by_locator[locator]), claims, strict=True)
         for value in lexical_stats(candidate, claim_view)]
        for locator in pool
    ]
    return np.asarray(rows, dtype=float).reshape(len(pool), 32)


def dense_scores(claim: str, document: dict, embedders) -> dict:
    """Compute first-stage scores, fragment observations and dense features.

    `embedders` must provide `.encode(list[str]) -> np.ndarray` of L2-normalized rows.
    """
    from .passages import FEATURE_QUERY_PREFIX, WHOLE_QUERY_PREFIX, feature_fragments, project_passages
    from .retrieval import BM25, hybrid

    s0_docs = s0_passages(document)
    documents, locators = project_passages(document)
    if not set(locators.values()) <= s0_docs.keys():
        raise ValueError("document projection and available passage view disagree")
    locator_to_slot = {loc: slot for slot, loc in locators.items()}

    claim = claim or ""
    q_embedder, a_embedder, e8b_embedder = embedders

    def encode_rows(embedder, texts):
        matrix = np.asarray(embedder.encode(list(texts)), dtype=np.float64)
        if matrix.ndim != 2 or len(matrix) != len(texts):
            raise ValueError("embedder returned an unexpected shape")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0, 1.0, norms)

    slot_list = list(documents)
    slot_texts = [documents[slot] for slot in slot_list]
    q_prefix = getattr(q_embedder, "query_prefix", WHOLE_QUERY_PREFIX)
    a_prefix = getattr(a_embedder, "query_prefix", WHOLE_QUERY_PREFIX)
    if hasattr(q_embedder, "clip_texts"):
        lexical_texts = q_embedder.clip_texts([claim, *slot_texts])
        lexical_claim, lexical_docs = lexical_texts[0], lexical_texts[1:]
    else:
        lexical_claim, lexical_docs = claim, slot_texts
    bm25_docs = dict(zip(slot_list, lexical_docs, strict=True))
    bm25_ranking = BM25(bm25_docs).rank(lexical_claim)
    b_table = {locators[slot]: score for slot, score in bm25_ranking}

    query_q = encode_rows(q_embedder, [q_prefix + claim])
    docs_q = encode_rows(q_embedder, slot_texts)
    q_scores = docs_q @ query_q[0]
    q_ranking = ordered({slot: float(score) for slot, score in zip(slot_list, q_scores, strict=True)})

    query_a = encode_rows(a_embedder, [a_prefix + claim])
    docs_a = encode_rows(a_embedder, slot_texts)
    a_scores = docs_a @ query_a[0]
    a_ranking = ordered({slot: float(score) for slot, score in zip(slot_list, a_scores, strict=True)})
    a_table = {locators[slot]: float(score) for slot, score in zip(slot_list, a_scores, strict=True)}

    h_slots = [slot for slot, _ in hybrid(bm25_ranking, q_ranking, POOL_DEPTH_HYBRID)]
    h_locators = [locators[slot] for slot in h_slots]

    s0_doc_list = list(s0_docs)
    fragments = feature_fragments(claim)
    e8b_prefix = getattr(e8b_embedder, "query_prefix", WHOLE_QUERY_PREFIX)
    e8b_feature_prefix = getattr(e8b_embedder, "feature_query_prefix", FEATURE_QUERY_PREFIX)
    e8b_docs = encode_rows(e8b_embedder, list(s0_docs.values()))
    queries = [e8b_prefix + claim, *(e8b_feature_prefix + fragment for fragment in fragments)]
    e8b_query = encode_rows(e8b_embedder, queries)
    similarities = e8b_query @ e8b_docs.T
    s0_lists = []
    for feature_scores in similarities[1:]:
        k = min(5, len(s0_doc_list))
        top = np.argsort(-feature_scores, kind="stable")[:k]
        s0_lists.append([[list(s0_doc_list[index]), float(feature_scores[index])] for index in top])
    e8b_table = {
        loc: float(similarities[0, index]) for index, loc in enumerate(s0_doc_list)
        if loc in set(locators.values())
    }
    s0_missing_abstract = document.get("abstract") is None

    sparse = {"s0": [[(tuple(loc), score) for loc, score in entries] for entries in s0_lists],
              "s0_missing_abstract": s0_missing_abstract}
    s0_threshold = threshold_set(sparse, 0.50)
    pool_locators = tuple(candidate_pool(h_locators, e8b_table, s0_threshold))
    tables = (b_table,
              {locators[slot]: float(score) for slot, score in zip(slot_list, q_scores, strict=True)},
              a_table,
              e8b_table)
    fused = np.mean([_z([table[loc] for loc in pool_locators]) for table in tables], axis=0)
    projected = Pool(pool_locators, {"BQA": fused}, {"BQA": _z(fused)},
                     {"BQA": rank(fused)}, np.zeros(len(pool_locators)))
    base = top5_features(projected, sparse["s0"], s0_threshold)
    return {
        "pool": pool_locators,
        "base": base,
        "s0": sparse["s0"],
        "s0_missing_abstract": s0_missing_abstract,
        "s0_threshold": s0_threshold,
        "tables": {"B": b_table, "Q": tables[1], "A": a_table, "E8B": e8b_table},
        "fused": fused,
        "sphere_slots": locator_to_slot,
    }


POOL_DEPTH_HYBRID = 100


def extract_views(claim: str, document: dict, pool) -> dict:
    """All label-free feature views for one claim and its candidate pool."""
    return {
        "base": np.asarray(pool["base"], dtype=float),
        "lexical": lexical_features(claim, document, pool["pool"]),
        "predeclared_lexical": predeclared_lexical_features(claim, document, pool["pool"]),
    }
