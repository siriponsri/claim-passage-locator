import numpy as np
import pytest

from claim_passage_locator.annotations import AnnotationView, DEFAULT_CONFIGURATIONS
from claim_passage_locator.embedders import HashingEmbedder
from claim_passage_locator.features import (
    Pool,
    candidate_pool,
    dense_scores,
    lexical_features,
    predeclared_lexical_features,
    rank,
    threshold_set,
    top5_features,
    z_normalize,
)
from claim_passage_locator.passages import project_passages
from claim_passage_locator.selection import extract_claim, fit_selector, select_locators
from claim_passage_locator.retrieval import BM25, hybrid, split_limitations
from claim_passage_locator.scoring import gold_from_breakdown


def paragraph(number):
    return ("paragraph", number)


def test_lexical_features_use_typed_locations_and_equal_feature_count():
    document = {"abstract": "Alpha \u03b2eta", "claims": ["Alpha beta 10", ""],
                "description": ["Nothing"] * 9 + ["Alpha \u03b2eta extra"]}
    pool = (("abstract", None), ("claim", 1), ("paragraph", 1), ("paragraph", 10))
    features = lexical_features("ALPHA_\u03b2eta", document, pool)
    assert features.shape == (4, 32)
    np.testing.assert_allclose(features[0, :8], (2, 1, 1, 1, 1, 1, 1, 1))
    np.testing.assert_allclose(features[0, 24:], (1, 0, 0, 0, 0, 0, 0, 0))
    assert features[1, 22] == pytest.approx(1 / 3)
    assert features[2, 28] == pytest.approx(0.1)
    assert features[2, 29] == 1
    assert features[3, 29] == 0
    assert list(features[:, 23]) == [1, 0, 0, 1]
    assert lexical_features("A", document, ()).shape == (0, 32)


def test_predeclared_lexical_view_has_32_columns_without_position_flags():
    document = {"abstract": "alpha beta gamma", "claims": ["beta delta epsilon"],
                "description": ["alpha beta delta", "short"]}
    pool = (("abstract", None), ("claim", 1), ("paragraph", 1))
    features = predeclared_lexical_features("alpha beta delta", document, pool)
    assert features.shape == (3, 32)
    # unigram view: shared count of first column (abstract has alpha, beta -> 2)
    assert features[0, 0] == 2
    # bigram view block starts at column 8
    assert features[1, 8] == 1
    # candidate coverage = shared / unique candidate tokens for first claim
    assert features[0, 1] == pytest.approx(2 / 3)


def test_top5_features_use_stored_rank_and_observed_max_independently():
    a, b, unseen = map(paragraph, (1, 2, 9))
    pool = Pool((a, b, unseen), {}, {"BQA": np.zeros(3)}, {"BQA": np.arange(3)}, np.zeros(3))
    lists = [
        [(paragraph(5), 0.99), (b, 0.98), (paragraph(3), 0.97), (paragraph(4), 0.96), (a, 0.93)],
        [(a, 0.70), (b, 0.65), (paragraph(6), 0.60), (paragraph(7), 0.55), (paragraph(8), 0.51)],
    ]
    matrix = top5_features(pool, lists, [a])
    np.testing.assert_array_equal(matrix[:, 2:], [
        [2, 1, 0, 0.93, 1],
        [2, 2, 0, 0.98, 0],
        [0, 0, 1, 0.51, 0],
    ])
    np.testing.assert_allclose(matrix[:, 1], [1, 1 - np.log(2) / np.log(3), 0])


def test_zero_feature_and_short_list_fallback():
    a, b = paragraph(1), paragraph(2)
    pool = Pool((a,), {}, {"BQA": np.zeros(1)}, {"BQA": np.arange(1)}, np.zeros(1))
    np.testing.assert_array_equal(top5_features(pool, [], []), [[0, 1, 0, 0, 1, 0, 0]])
    pool = Pool((a, b), {}, {"BQA": np.zeros(2)}, {"BQA": np.arange(2)}, np.zeros(2))
    np.testing.assert_array_equal(top5_features(pool, [[(a, -0.2)]], [])[:, 2:],
                                  [[1, 1, 0, -0.2, 0], [0, 0, 1, 0, 0]])


def test_candidate_pool_and_threshold_set_rules():
    e8b = {paragraph(n): -n for n in range(1, 103)}
    out = candidate_pool([paragraph(2), paragraph(1)], e8b,
                         [paragraph(102), paragraph(101), paragraph(2), paragraph(102)])
    assert out == [paragraph(n) for n in (2, 1, *range(3, 103))]
    a, b = paragraph(1), paragraph(2)
    row = {"s0": [[(a, 0.5), (b, 0.49)], [(a, 0.6)]], "s0_missing_abstract": False}
    assert threshold_set(row, 0.50) == [a]
    assert threshold_set(row, 0.45) == [a, b]
    assert threshold_set({**row, "s0_missing_abstract": True}, 0.40) == []


def test_retrieval_kernels_and_limitation_split():
    assert z_normalize([1.0, 1.0]) == (0.0, 0.0)
    assert np.isclose(z_normalize([0.0, 2.0])[1], 1.0)
    rng = np.random.default_rng(3)
    assert rank(np.array([0.5, 0.9, 0.5])).tolist() == [1, 0, 2]
    documents = {"a": "alpha beta", "b": "alpha gamma", "c": "delta"}
    ranking = BM25(documents).rank("alpha")
    assert ranking[0][0] in {"a", "b"}
    assert dict(ranking)["c"] == 0.0
    fused = hybrid([("a", 2.0), ("b", 1.0)], [("b", 2.0), ("a", 1.0)], 10)
    assert [key for key, _ in fused] == ["a", "b"]
    spans = split_limitations("alpha; beta wherein gamma")
    assert [span.text for span in spans] == ["alpha", "beta", "wherein gamma"]


def test_dense_scores_and_claim_feature_extraction_are_deterministic():
    document = {
        "abstract": "A device comprising a sensor and a controller.",
        "claims": ["A device comprising a sensor; and a controller configured to log data."],
        "description": ["The device includes a sensor.", "The controller stores measurements.", "Unrelated text."],
    }
    claim = "A device comprising a sensor; and a controller configured to log data."
    embedders = (HashingEmbedder(), HashingEmbedder(), HashingEmbedder())
    scored = dense_scores(claim, document, embedders)
    assert scored["tables"].keys() == {"B", "Q", "A", "E8B"}
    slots, locators = project_passages(document)
    assert set(scored["tables"]["B"]).issubset(set(locators.values()))
    assert scored["base"].shape == (len(scored["pool"]), 7)
    assert scored["pool"] == tuple(dict.fromkeys(scored["pool"]))
    again = dense_scores(claim, document, embedders)
    assert again["pool"] == scored["pool"]
    np.testing.assert_allclose(again["base"], scored["base"])

    provider = type("Provider", (), {
        "annotate": lambda self, claim, document: {
            "qwen3_8b_full_single": [{"relevant_passages": [
                {"kind": "paragraph", "number": 1, "relevance": "Direct disclosure"}
            ]}],
            "qwen3_4b_full_single": {"parsed": False},
        }
    })()
    case = extract_claim("app1", claim, document, embedders, annotation_provider=provider)
    assert case.matched.shape == (len(case.locators), 32)
    assert case.predeclared.shape == (len(case.locators), 32)
    assert case.annotations.shape == (len(case.locators), 32)
    assert case.matrix("matched_lexical").shape[1] == 39
    assert case.matrix("annotation").shape[1] == 39
    assert case.matrix("combined").shape[1] == 71


def test_fit_and_select_on_synthetic_claims():
    document = {
        "abstract": "A device comprising a sensor.",
        "claims": ["A device comprising a sensor and a controller."],
        "description": ["The device includes a sensor.", "The controller logs values."],
    }
    embedders = (HashingEmbedder(), HashingEmbedder(), HashingEmbedder())
    cases = [
        extract_claim(f"c{i}", "A device comprising a sensor and a controller.", document, embedders)
        for i in range(4)
    ]
    gold = {}
    for i, case in enumerate(cases):
        gold[case.key] = frozenset({case.locators[0]}) if i % 2 == 0 else frozenset({case.locators[-1]})
    fit = fit_selector(cases, gold, "matched_lexical")
    assert fit["calibration"] == "Platt"
    assert len(fit["slopes"]) == 39
    prediction = select_locators(cases[0], fit, "matched_lexical")
    assert set(prediction).issubset(set(cases[0].locators))


def test_gold_from_breakdown_reads_reference_locators():
    breakdown = {"breakdown": [{"feature": "f", "prior_art_passages": [
        {"reference": ["claim", 3]}, {"reference": ["paragraph", 12]}, {"reference": ["claim", 3]}
    ]}]}
    assert gold_from_breakdown(breakdown) == frozenset({("claim", 3), ("paragraph", 12)})
