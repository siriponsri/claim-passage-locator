"""Claim passage locator: a standalone passage selector for examiner-cited prior art.

This package is decision support for locating passages in a supplied patent
document. It gives no legal opinion and does not assess novelty, inventive
step, claim coverage, infringement or freedom to operate.
"""

from .decoding import (
    Calibrator,
    expected_f1_set,
    fit_lexical_logit,
    fit_platt,
    from_fit,
    frozen_probabilities,
)
from .scoring import gold_from_breakdown, macro_strict_f1, strict_f1
from .bootstrap import bootstrap, connected_components

__all__ = [
    "Calibrator",
    "bootstrap",
    "connected_components",
    "expected_f1_set",
    "fit_lexical_logit",
    "fit_platt",
    "from_fit",
    "frozen_probabilities",
    "gold_from_breakdown",
    "macro_strict_f1",
    "strict_f1",
]
