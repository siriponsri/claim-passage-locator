"""Platt-calibrated logistic fit and the expected-F1 prefix decoder."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit

from .features import rank


@dataclass(frozen=True)
class Calibrator:
    mode: str
    coefficients: np.ndarray
    knots: np.ndarray | None = None

    def predict(self, features):
        if self.mode == "Platt":
            return expit(self.coefficients[0] + features @ self.coefficients[1:])
        return np.interp(features.sum(axis=1), self.knots, self.coefficients)

    def summary(self):
        if self.mode == "Platt":
            return {"intercept": float(self.coefficients[0]), "slopes": self.coefficients[1:].tolist()}
        return {"score_knots": len(self.knots), "probability_levels": len(np.unique(self.coefficients))}


def fit_platt(features, labels, *, max_steps=None):
    """Fit the regularized logistic model: unpenalized intercept, unit squared slope penalty.

    Minimizes summed unweighted logistic loss plus 0.5 * ||slopes||^2.
    """
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    if len(np.unique(labels)) != 2:
        raise ValueError("calibration fold must contain both observed label classes")
    design = np.column_stack((np.ones(len(features)), features))
    initial = np.zeros(design.shape[1])
    initial[0] = logit(labels.mean())

    def objective(coefficients):
        logits = design @ coefficients
        loss = -np.where(labels, log_expit(logits), log_expit(-logits)).sum()
        penalty = np.r_[0.0, coefficients[1:]]
        gradient = design.T @ (expit(logits) - labels) + penalty
        return float(loss + 0.5 * (penalty @ penalty)), gradient

    options = {"ftol": 1e-13, "gtol": 1e-6}
    if max_steps is not None:
        options.update(maxiter=max_steps, maxfun=max_steps)
    fitted = minimize(objective, initial, jac=True, method="L-BFGS-B", options=options)
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise ValueError(f"Platt fit failed: {fitted.message}")
    return Calibrator("Platt", fitted.x)


def fit_lexical_logit(features, labels):
    """Minimize the same Platt objective in well-conditioned coordinates."""
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    if len(np.unique(labels)) != 2:
        raise ValueError("lexical control needs both observed label classes")
    center = features.mean(axis=0)
    scales = np.maximum(features.std(axis=0), 1.0)
    design = np.column_stack((np.ones(len(features)), (features - center) / scales))
    penalty = np.r_[0.0, scales ** -2]
    initial = np.zeros(design.shape[1])
    initial[0] = logit(labels.mean())

    def objective(coef):
        logits = design @ coef
        loss = -np.where(labels, log_expit(logits), log_expit(-logits)).sum()
        gradient = design.T @ (expit(logits) - labels) + penalty * coef
        return float(loss + 0.5 * ((penalty * coef) @ coef)), gradient

    def hessian(coef):
        logits = design @ coef
        weights = expit(logits) * expit(-logits)
        return design.T @ (weights[:, None] * design) + np.diag(penalty)

    tolerance = 1e-6
    fitted = minimize(objective, initial, method="trust-exact", jac=True, hess=hessian,
                      options={"maxiter": 200, "gtol": tolerance})
    if not np.isfinite(fitted.x).all() or np.linalg.norm(objective(fitted.x)[1]) > tolerance:
        raise ValueError(f"lexical control did not converge: {fitted.message}")
    slopes = fitted.x[1:] / scales
    intercept = fitted.x[0] - center @ slopes
    return Calibrator("Platt", np.r_[intercept, slopes])


def expected_f1_set(probabilities, missed_gold):
    """Return indices of the prefix with greatest approximate expected F1.

    Approximate F1 of prefix k is 2*sum(p[1..k]) / (k + sum(p) + missed_gold).
    Empty selection has utility zero; ties go to the shorter prefix; pool order
    breaks exact probability ties.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    order = rank(probabilities)
    expected_gold = probabilities.sum() + missed_gold
    utility = 2 * np.cumsum(probabilities[order]) / (np.arange(1, len(order) + 1) + expected_gold)
    best_k = int(np.argmax(np.r_[0.0, utility]))
    return order[:best_k]


def frozen_probabilities(state: dict, features):
    return Calibrator("Platt", np.asarray([state["intercept"], *state["slopes"]])).predict(features)


def prefix(pool, probabilities, missed):
    return tuple(pool[index] for index in expected_f1_set(probabilities, missed))


def from_fit(pool, features, state: dict):
    """Decode one claim's candidate pool with a frozen fit dictionary."""
    return prefix(pool, frozen_probabilities(state, features), state["expected_missed_gold"])


def make_fit(calibrator: Calibrator, expected_missed_gold: float, features=()) -> dict:
    return {
        "calibration": calibrator.mode,
        "features": list(features),
        "intercept": float(calibrator.coefficients[0]),
        "slopes": [float(value) for value in calibrator.coefficients[1:]],
        "expected_missed_gold": float(expected_missed_gold),
    }
