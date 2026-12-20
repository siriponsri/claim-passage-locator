# Claim Passage Locator

Standalone code for the passage selector in **"Selecting Examiner-Cited Patent Passages: A Confirmatory Test of Language-Model Annotations and an Exploratory Lexical Reference"** (Siripon Srihangpiboon; co-author pending).

Given a rejected application claim and a supplied prior-art patent, the selector builds a candidate passage pool, scores each passage with a regularized logistic model, and returns a prefix chosen by approximate expected F1. It supports the five selector arms analysed in the paper:

| Feature set | Features | Source of features |
| --- | ---: | --- |
| `retrieval` | 7 | Reciprocal rank fusion and fragment-rank statistics |
| `annotation` | 39 (7 + 32) | Retrieval plus 32 optional annotation flags |
| `predeclared_lexical` | 39 (7 + 32) | Retrieval plus eight statistics on four token views |
| `matched_lexical` | 39 (7 + 32) | Retrieval, 16 overlap, 8 length/style and 8 section/position features |
| `combined` | 71 (7 + 32 + 32) | Retrieval, matched lexical columns and annotation flags |

The implementation reproduces the paper's components: the candidate pool (BM25 plus dense rank fusion, E8B top-100 and baseline locators in canonical order), retrieval features, matched 32-column lexical/positional features, the predeclared lexical view, a regularized logistic fit with Platt calibration (unpenalized intercept, unit squared slope penalty), the expected-F1 prefix decoder, the strict claim-level macro F1 scorer, family-component grouping and the family-component paired bootstrap.

**Decision support only, no legal opinion.** The selector locates candidate passages in a supplied document. It does not assess novelty, inventive step, claim coverage, infringement or freedom to operate, and an empty or short output does not show that a document lacks relevant passages. Reviewers must verify locators against the source text.

## Install

Python 3.10 or newer is required.

```bash
pip install -e .
pip install -e ".[test]"     # pytest
pip install -e ".[hf]"       # optional Hugging Face dense embedders
```

## Data: FiNE-Patents (not redistributed)

This repository contains **no benchmark data, no judgments, no predictions and no model weights**.

Obtain the FiNE-Patents benchmark from the public release at [boschresearch/fine-patents](https://github.com/boschresearch/fine-patents), pinned at revision `33b4fc8a6e5871541a0e6c3997c17842c669e910`. Follow the repository's README to join the numbered archive parts, verify their checksums, and extract. The unpacked layout is `data/packaged/<application>/` with `metadata.json`, `rejected_patent.json`, `cited_patent.json` and `breakdown.json`.

- FiNE-Patents data and evaluator: Bosch Research, licensed **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/); upstream code also carries MIT. Cite Knappich, Hätty, Razniewski & Friedrich (2026), *Is it novel and why? Fine-grained patent novelty prediction based on passage retrieval*, SIGIR 2026, pp. 845-856, https://doi.org/10.1145/3805712.3809576.
- The paper's optional dense embedders are downloaded separately from Hugging Face and are **not** included here:
  - `Qwen/Qwen3-Embedding-0.6B`, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, Apache-2.0.
  - `patentmechanics/anticipate-0.6b`, revision `db5648562d9cb7d9407ddc87e83c7f864b1851c0`, Apache-2.0.
  - `Qwen/Qwen3-Embedding-8B`, revision `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`, Apache-2.0.
- The code in this repository is licensed **Apache-2.0** (see `LICENSE`).

## Run

The CLI reads an extracted FiNE-Patents copy (`--data PATH`) and a split (`train`, `val` or `test`). Dense retrieval uses `--embedder`:

- `huggingface`: load the three pinned public checkpoints above (requires the `hf` extra and a GPU for practical speed);
- `hashing`: deterministic offline embedder for smoke runs and plumbing checks only, not the paper's retrieval model;
- `module:factory`: your own plugin returning `(q, anticipate, e8b)` embedders, each with `encode(list[str]) -> array` of normalized rows and optional `query_prefix`. See `src/claim_passage_locator/embedders.py`.

Example end-to-end run on validation with the matched lexical selector:

```bash
claim-passage-locator fit \
  --data /path/to/fine-patents --split train \
  --embedder huggingface --feature-set matched_lexical \
  --output fit.json

claim-passage-locator predict \
  --data /path/to/fine-patents --split val \
  --embedder huggingface --fit fit.json \
  --output predictions.json

claim-passage-locator score \
  --data /path/to/fine-patents --split val \
  --predictions predictions.json \
  --baseline baseline-predictions.json \
  --components families.json \
  --draws 10000 --output score.json
```

- `fit` reads `breakdown.json` references, fits the selected feature set, records the mean out-of-pool reference count `expected_missed_gold`, and writes a frozen fit JSON.
- `predict` never reads `breakdown.json`; it writes strict `(kind, number)` locators per application.
- `score` computes strict F1 per evaluable claim and macro F1 on the paper's 0-100 scale (`strict_claim_f1_points`). With `--baseline` it runs the paired family-component bootstrap (`effect_points`, `ci95_points`, one-sided `p`, `status`). `--components` accepts either a JSON map from application ID to component ID or `{"linkage": ..., "records": ...}` for `group_families` (publication records need a Google Patents `family` ID; linkage rows need `application_id`, `cited_id` and `rejected_id`). Without `--components` each application is its own component.
- `predeclared_lexical` selects a token-view view of 32 columns; `matched_lexical` uses the 32-column lexical/section/position view; `combined` adds annotation columns.

### Optional language-model annotations

Annotation generation is not included and no model weights ship here. Supply precomputed annotations with `--annotations FILE` (JSON mapping the cited `publication_number` or `"*"` to a mapping from configuration name to a FiNE-style feature list or `{"parsed": false}`), or plug in a provider with `--annotation-plugin module:factory` whose object implements `annotate(claim, document) -> {configuration: features_or_view}`. Unparsed or missing configurations contribute zero flags; a parsed empty annotation has the same zero representation. The five default configuration names are in `annotations.py`; their flags carry no legal meaning.

## How outputs map to the paper

- Feature counts in the table above correspond to **Table 2** of the paper. `matched_lexical` is the exploratory reference; `annotation` and `retrieval` match the prespecified selector arms. The `combined` arm adds the 32 annotation columns to the 32 matched lexical columns.
- Per-claim `strict F1 = 2|A ∩ G| / (|A| + |G|)` uses exact `(kind, number)` matches, collapses duplicate locators, counts out-of-pool references in the denominator, returns 0 for an empty prediction when references exist, and is undefined (skipped) when the reference set is empty. Multiplying the mean over evaluable claims by 100 gives the macro F1 points in **Tables 3, 4 and 5**.
- `score --baseline` reports the paired difference in points and the 95% percentile interval from 10,000 paired bootstrap draws resampling linked family components with claims weighted equally. These correspond to the contrast columns in **Table 3** (official test), **Table 4** (validation contrasts) and **Table 5** (annotation increment across cohorts). The one-sided tail area `p` is `(1 + #{draw mean <= margin}) / (draws + 1)`.
- The scores reported in the paper reflect frozen fits and model checkpoints; exact reproduction requires the same FiNE-Patents revision, embedder checkpoints, annotation outputs and split membership. The repository does not include the paper's frozen coefficients, predictions or annotations.

## Tests

```bash
python -m pytest -q
```

Tests use small synthetic fixtures only and exercise the decoder, Platt and preconditioned logistic fits, strict F1 and macro scoring, family grouping, the paired bootstrap, feature extraction, the annotation matrix and the CLI on a synthetic FiNE-Patents-style directory.

## Layout

```
src/claim_passage_locator/
  passages.py      document projection, locators, claim fragments
  retrieval.py     tokenizer, BM25, reciprocal rank fusion, limitation spans
  features.py      candidate pool, retrieval features, matched and predeclared lexical views
  annotations.py   optional annotation interface and 32-column flag matrix
  decoding.py      Platt fits and expected-F1 prefix decoder
  embedders.py     optional Hugging Face embedders and plugin loader
  selection.py     feature assembly, fitting and selection
  scoring.py       strict F1, macro F1, gold parsing, family components
  bootstrap.py     family-component paired bootstrap
  fine_patents.py  reader for a user-supplied FiNE-Patents copy
  cli.py           fit / predict / score commands
tests/             synthetic fixtures
```
