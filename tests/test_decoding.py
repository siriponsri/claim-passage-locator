import numpy as np
import pytest

from claim_passage_locator.annotations import AnnotationView, annotation_matrix, feature_names, view_from_features
from claim_passage_locator.decoding import (
    Calibrator,
    expected_f1_set,
    fit_lexical_logit,
    fit_platt,
    from_fit,
    make_fit,
)


def test_expected_f1_prefix_hand_computed_and_shorter_tie_wins():
    probabilities = np.array([0.9, 0.8, 0.1])
    # Total probability is 1.8. Prefix utility:
    # k=1: 1.8/(1+1.8)=0.643; k=2: 3.4/(2+1.8)=0.895; k=3: 3.6/(3+1.8)=0.750.
    assert expected_f1_set(probabilities, 0.0).tolist() == [0, 1]
    # A large missed-gold count lowers every nonempty prefix; k=1 still wins here.
    assert expected_f1_set(np.array([0.9, 0.1]), 5.0).tolist() == [0]
    # Empty selection has utility zero and wins ties among zero-probability candidates.
    assert expected_f1_set(np.array([0.0, 0.0]), 0.0).tolist() == []


def test_expected_f1_respects_pool_order_on_probability_ties():
    probabilities = np.array([0.6, 0.6, 0.2])
    order = expected_f1_set(probabilities, 0.1)
    assert order.tolist()[:2] == [0, 1]


def test_platt_and_preconditioned_lexical_fit_agree():
    rng = np.random.Generator(np.random.PCG64(7))
    features = rng.normal(size=(80, 4))
    logits = -0.4 + features @ np.array([1.2, -0.7, 0.3, 0.0])
    labels = rng.random(80) < 1 / (1 + np.exp(-logits))
    labels[0], labels[1] = True, False
    original = fit_platt(features, labels)
    recovered = fit_lexical_logit(features, labels)
    np.testing.assert_allclose(recovered.predict(features), original.predict(features), atol=1e-5)
    np.testing.assert_allclose(recovered.coefficients, original.coefficients, atol=1e-4)
    assert original.summary()["intercept"] == pytest.approx(original.coefficients[0])
    with pytest.raises(ValueError):
        fit_platt(features, np.zeros(len(labels), dtype=bool))


def test_from_fit_uses_frozen_coefficients_and_missed_gold():
    pool = (("claim", 1), ("claim", 2), ("paragraph", 3))
    features = np.array([[2.0], [1.0], [-1.0]])
    fit = make_fit(Calibrator("Platt", np.array([0.0, 1.0])), 0.0, ("x",))
    # Probabilities are expit([2, 1, -1]) = [0.881, 0.731, 0.269], total 1.881.
    # k=1: 1.762/2.881=0.612; k=2: 3.224/3.881=0.831; k=3: 3.762/4.881=0.771.
    assert from_fit(pool, features, fit) == (("claim", 1), ("claim", 2))
    fit["expected_missed_gold"] = 50.0
    # With a large missed count the denominator dominates: k=1 0.0339, k=2 0.0596, k=3 0.0684.
    assert from_fit(pool, features, fit) == (("claim", 1), ("claim", 2), ("paragraph", 3))


def test_annotation_matrix_flags_and_agreement_counts():
    configs = ("full", "restricted")
    locators = (("claim", 1), ("paragraph", 2))
    views = {
        "full": AnnotationView(True, {("claim", 1): {"Direct disclosure"}}, frozenset({("claim", 1)})),
        "restricted": AnnotationView(
            True, {("claim", 1): {"Partial disclosure", "Not relevant"}}, frozenset({("claim", 1)})
        ),
    }
    matrix = annotation_matrix(locators, views, configs)
    assert matrix.shape == (2, 2 * 6 + 2)
    assert feature_names(configs)[-2:] == ("annotation_citation_count", "annotation_disclosure_count")
    first = matrix[0].tolist()
    assert first[0] == 1  # full cited
    assert first[1] == 1  # full direct disclosure
    assert first[6] == 1  # restricted cited
    assert first[9] == 1  # restricted partial disclosure
    assert first[-2] == 2  # both configurations cite
    assert first[-1] == 2  # disclosure count uses the three disclosure categories
    parsed = view_from_features([{"relevant_passages": [{"kind": "paragraph", "number": 2,
                                                         "relevance": "Implicit disclosure"}]}])
    assert parsed.parsed and ("paragraph", 2) in parsed.disclosure
