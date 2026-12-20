"""Optional pluggable language-model annotation interface and annotation feature matrix.

This module does not generate annotations and includes no model weights. A caller
supplies, per candidate locator and per annotation configuration, either:
  * a parsed output in the FiNE-Patents feature format, a list of objects with a
    `relevant_passages` list of `{kind, number, relevance}` entries; or
  * an `AnnotationView` with the categories already extracted.

Unparsed or missing configurations contribute zero flags. A successfully parsed
empty annotation has the same zero representation, so zero alone does not
distinguish non-citation from parse failure.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

CATEGORIES = (
    "Direct disclosure",
    "Implicit disclosure",
    "Partial disclosure",
    "Contextually relevant",
    "Not relevant",
)
DISCLOSURE = frozenset({"Direct disclosure", "Implicit disclosure", "Partial disclosure"})
AGREEMENT = ("annotation_citation_count", "annotation_disclosure_count")
DEFAULT_CONFIGURATIONS = (
    "qwen3_8b_full_single",
    "qwen3_8b_restricted_single",
    "qwen3_4b_full_single",
    "qwen3_4b_restricted_single",
    "qwen3_8b_hierarchical",
)


@dataclass(frozen=True)
class AnnotationView:
    parsed: bool
    categories: dict
    disclosure: frozenset


EMPTY_VIEW = AnnotationView(False, {}, frozenset())


def view_from_features(features) -> AnnotationView:
    """Project fixture-format annotations into per-locator category sets."""
    categories = defaultdict(set)
    for feature in features:
        for reference in feature.get("relevant_passages", ()):
            locator = (reference["kind"], reference["number"])
            categories[locator].add(reference["relevance"])
    return AnnotationView(True, dict(categories), frozenset(
        loc for loc, labels in categories.items() if not DISCLOSURE.isdisjoint(labels)
    ))


class AnnotationProvider(Protocol):
    """Interface for an optional annotation generator.

    `annotate(claim, document)` returns a mapping from configuration name to
    `AnnotationView` or a list in the FiNE-Patents feature format.
    """

    def annotate(self, claim: str, document: dict) -> dict:
        ...


def feature_names(configurations=DEFAULT_CONFIGURATIONS):
    labels = ("cited", *(name.lower().replace(" ", "_") for name in CATEGORIES))
    flags = tuple(f"{config}_{label}" for config in configurations for label in labels)
    return flags + (AGREEMENT if len(configurations) > 1 else ())


def normalize_views(outputs: dict, configurations=DEFAULT_CONFIGURATIONS) -> dict:
    views = {}
    for config in configurations:
        value = (outputs or {}).get(config)
        if value is None:
            views[config] = EMPTY_VIEW
        elif isinstance(value, AnnotationView):
            views[config] = value
        elif isinstance(value, list):
            views[config] = view_from_features(value)
        elif isinstance(value, dict) and "parsed" in value and "categories" not in value:
            if not value["parsed"]:
                views[config] = EMPTY_VIEW
            else:
                views[config] = view_from_features(value.get("features", []))
        elif isinstance(value, dict) and "parsed" in value:
            categories = {tuple(key): set(labels) for key, labels in value.get("categories", {}).items()}
            views[config] = AnnotationView(
                bool(value["parsed"]), categories,
                frozenset(tuple(loc) for loc in value.get("disclosure", ())),
            )
        else:
            raise TypeError(f"unrecognized annotation value for configuration {config}")
    return views


def annotation_matrix(locators, views: dict, configurations=DEFAULT_CONFIGURATIONS) -> np.ndarray:
    """Six flags per configuration (any citation plus five categories) and two agreement counts."""
    values = []
    for loc in locators:
        categories = [views[config].categories.get(loc, ()) for config in configurations]
        flags = [flag for labels in categories for flag in (bool(labels), *(c in labels for c in CATEGORIES))]
        if len(configurations) > 1:
            flags.extend((
                sum(bool(labels) for labels in categories),
                sum(loc in views[config].disclosure for config in configurations),
            ))
        values.append(flags)
    return np.asarray(values, dtype=float).reshape(len(locators), len(feature_names(configurations)))


def annotations_for(provider: Callable | AnnotationProvider | None, claim: str, document: dict,
                    configurations=DEFAULT_CONFIGURATIONS) -> dict:
    if provider is None:
        return {config: EMPTY_VIEW for config in configurations}
    outputs = provider.annotate(claim, document) if hasattr(provider, "annotate") else provider(claim, document)
    return normalize_views(outputs, configurations)
