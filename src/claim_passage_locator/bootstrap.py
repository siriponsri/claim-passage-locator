"""Query-weighted paired bootstrap resampling family components."""

from collections import Counter
import math
from numbers import Real

from .scoring import connected_components

DRAWS = 10_000
SEED = 20261203


def bootstrap(components: dict[str, str], treatment: dict, control: dict, *,
              margin: float = 0.0, seed: int = SEED, draws: int = DRAWS) -> dict:
    """Paired bootstrap over components, weighting sampled claims equally.

    Each draw samples components with replacement; the statistic is the pooled
    mean difference over all claims in the sampled components. The two-sided
    95% interval uses linear percentile interpolation. The one-sided tail area
    p = (1 + #{draw mean <= margin}) / (draws + 1).
    """
    import numpy as np

    if (not set(treatment).issubset(components) or not set(control).issubset(components)
            or {key for key, val in treatment.items() if val is not None}
            != {key for key, val in control.items() if val is not None}):
        raise ValueError("paired endpoint has missing or unpaired queries")
    try:
        ids = sorted(set(components.values()))
    except TypeError:
        ids = sorted(set(components.values()), key=str)
    grouped = {component: [] for component in ids}
    for key, component in sorted(components.items(), key=lambda item: str(item[0])):
        if treatment.get(key) is not None:
            a, b = treatment[key], control[key]
            if any(not isinstance(value, Real) or not math.isfinite(value) for value in (a, b)):
                raise ValueError("non-finite paired endpoint")
            grouped[component].append(float(a) - float(b))
    weights = np.array([len(grouped[key]) for key in ids], dtype=np.int64)
    totals = np.array([math.fsum(grouped[key]) for key in ids], dtype=np.float64)
    queries = int(weights.sum())
    counts = Counter(components.values())
    largest = min(ids, key=lambda key: (-counts[key], str(key))) if ids else None
    labels = {key: key if isinstance(key, str) else f"component-{index + 1:06}"
              for index, key in enumerate(ids)}
    outcomes = {
        "effect": float(totals.sum() / queries) if queries else None,
        "margin": margin, "p": 1.0, "ci95": None, "query_count": queries,
        "component_count": len(ids),
        "component_query_weights": {labels[key]: counts[key] for key in ids},
        "scope_query_weights": dict(zip(labels.values(), map(int, weights), strict=True)),
        "largest_component": labels.get(largest), "largest_size": counts.get(largest),
        "leave_largest_out": None, "undefined_draws": 0, "draws_requested": draws, "seed": seed,
    }
    if largest is not None:
        index = ids.index(largest)
        remaining = queries - weights[index]
        if remaining:
            outcomes["leave_largest_out"] = float((totals.sum() - totals[index]) / remaining)
    if not queries or len(ids) < 2:
        return {**outcomes, "status": "EMPTY_ENDPOINT" if not queries else "SINGLE_COMPONENT"}

    rng = np.random.Generator(np.random.PCG64(seed))
    means = np.full(draws, np.nan)
    for start in range(0, draws, 128):
        group = means[start:start + 128]
        samples = rng.integers(0, len(ids), size=(len(group), len(ids)))
        denominator = weights[samples].sum(axis=1)
        np.divide(totals[samples].sum(axis=1), denominator, where=denominator != 0, out=group)
    finite = np.isfinite(means)
    outcomes["undefined_draws"] = int((~finite).sum())
    if not finite.all():
        return {**outcomes, "status": "UNDEFINED_DRAWS"}
    outcomes["ci95"] = list(map(float, np.percentile(means, [2.5, 97.5], method="linear")))
    if math.isclose(float(means.min()), float(means.max()), abs_tol=1e-15, rel_tol=0.0):
        return {**outcomes, "status": "DEGENERATE_VARIANCE"}
    outcomes["p"] = (1 + int((means <= margin).sum())) / (draws + 1)
    return {**outcomes, "status": "VALID"}


__all__ = ["DRAWS", "SEED", "bootstrap", "connected_components"]
