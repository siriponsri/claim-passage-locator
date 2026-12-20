"""Feature assembly, fitting and selection for one claim at a time."""

from dataclasses import dataclass

import numpy as np

from .annotations import (
    DEFAULT_CONFIGURATIONS,
    EMPTY_VIEW,
    annotation_matrix,
    annotations_for,
    feature_names as annotation_feature_names,
)
from .decoding import Calibrator, expected_f1_set, fit_lexical_logit, fit_platt, make_fit
from .features import (
    LEXICAL_FEATURES,
    P_FEATURES,
    PREDECLARED_FEATURES,
    dense_scores,
    lexical_features,
    predeclared_lexical_features,
)

FEATURE_SETS = ("retrieval", "annotation", "predeclared_lexical", "matched_lexical", "combined")


@dataclass
class ClaimFeatures:
    key: str
    locators: tuple
    base: np.ndarray
    matched: np.ndarray
    predeclared: np.ndarray
    annotations: np.ndarray
    annotation_names: tuple

    def matrix(self, feature_set: str) -> np.ndarray:
        if feature_set == "retrieval":
            return self.base
        if feature_set == "annotation":
            return np.column_stack((self.base, self.annotations))
        if feature_set == "predeclared_lexical":
            return np.column_stack((self.base, self.predeclared))
        if feature_set == "matched_lexical":
            return np.column_stack((self.base, self.matched))
        if feature_set == "combined":
            return np.column_stack((self.base, self.matched, self.annotations))
        raise ValueError(f"unknown feature set: {feature_set}")


def feature_names(feature_set: str, annotation_configs=DEFAULT_CONFIGURATIONS) -> tuple:
    base = P_FEATURES
    annotation = annotation_feature_names(annotation_configs)
    if feature_set == "retrieval":
        return tuple(base)
    if feature_set == "annotation":
        return (*base, *annotation)
    if feature_set == "predeclared_lexical":
        return (*base, *PREDECLARED_FEATURES)
    if feature_set == "matched_lexical":
        return (*base, *LEXICAL_FEATURES)
    if feature_set == "combined":
        return (*base, *LEXICAL_FEATURES, *annotation)
    raise ValueError(f"unknown feature set: {feature_set}")


def extract_claim(key: str, claim: str, document: dict, embedders, *,
                  annotation_provider=None,
                  annotation_configs=DEFAULT_CONFIGURATIONS) -> ClaimFeatures:
    """Run candidate retrieval and extract every label-free feature view for one claim."""
    scored = dense_scores(claim, document, embedders)
    pool = scored["pool"]
    base = np.asarray(scored["base"], dtype=float)
    matched = lexical_features(claim, document, pool)
    predeclared = predeclared_lexical_features(claim, document, pool)
    views = annotations_for(annotation_provider, claim, document, annotation_configs)
    annotation_values = annotation_matrix(pool, views, annotation_configs)
    return ClaimFeatures(
        key=key,
        locators=tuple(pool),
        base=base,
        matched=matched,
        predeclared=predeclared,
        annotations=annotation_values,
        annotation_names=annotation_feature_names(annotation_configs),
    )


def fit_selector(cases: list[ClaimFeatures], gold_by_key: dict, feature_set: str, *,
                 annotation_configs=DEFAULT_CONFIGURATIONS) -> dict:
    """Fit one selector on training claims with their recorded locator sets."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set: {feature_set}")
    labels, blocks = [], []
    missed = []
    for case in cases:
        gold = set(gold_by_key.get(case.key, ()))
        matrix = case.matrix(feature_set)
        if len(matrix) != len(case.locators):
            raise ValueError("feature rows differ from the candidate pool")
        blocks.append(matrix)
        labels.append(np.array([locator in gold for locator in case.locators], dtype=bool))
        missed.append(len(gold.difference(case.locators)))
    if not cases:
        raise ValueError("no training claims")
    features = np.concatenate(blocks, axis=0)
    targets = np.concatenate(labels)
    expected_missed = float(np.mean(missed))
    if feature_set in ("retrieval", "annotation"):
        model = fit_platt(features, targets)
    else:
        model = fit_lexical_logit(features, targets)
    fit = make_fit(model, expected_missed, feature_names(feature_set, annotation_configs))
    fit["feature_set"] = feature_set
    return fit


def select_locators(case: ClaimFeatures, fit: dict, feature_set: str) -> tuple:
    """Decode one claim with a frozen fit dictionary."""
    matrix = case.matrix(feature_set)
    if len(fit.get("slopes", ())) != matrix.shape[1]:
        raise ValueError("fit coefficient count differs from the feature matrix")
    if fit.get("calibration") != "Platt":
        raise ValueError("only Platt calibration is supported")
    coefficients = np.asarray([fit["intercept"], *fit["slopes"]], dtype=float)
    probabilities = Calibrator("Platt", coefficients).predict(matrix)
    return tuple(
        case.locators[index]
        for index in expected_f1_set(probabilities, fit["expected_missed_gold"])
    )
