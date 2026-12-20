import math
import pytest

from claim_passage_locator.bootstrap import bootstrap, connected_components
from claim_passage_locator.scoring import (
    component_sizes,
    group_families,
    macro_strict_f1,
    strict_f1,
    strict_recall_at_5,
)


def test_strict_f1_matches_and_edge_cases():
    locator = ("paragraph", 15)
    assert strict_f1({locator}, [locator, locator]) == 1.0
    assert strict_f1({locator}, []) == 0.0
    assert strict_f1(set(), [locator]) is None
    assert strict_f1({("claim", 1), ("claim", 2)}, [("claim", 1)]) == pytest.approx(2 / 3)
    assert strict_recall_at_5([("claim", 1), ("claim", 2)], {("claim", 2)}) == 1.0
    assert strict_recall_at_5([], {("claim", 2)}) == 0.0
    assert strict_recall_at_5([("claim", 1)], set()) is None


def test_macro_strict_f1_skips_empty_gold_and_scales():
    gold = {"a": {("claim", 1)}, "b": {("claim", 2)}, "c": set()}
    predictions = {"a": [("claim", 1)], "b": [], "c": [("claim", 3)]}
    value, count = macro_strict_f1(gold, predictions)
    assert count == 2
    assert value == pytest.approx(0.5)
    points, _ = macro_strict_f1(gold, predictions, points=True)
    assert points == pytest.approx(50.0)


def test_connected_components_share_nodes_across_roles():
    query_nodes = {"a": ("application", "EP1"), "b": ("application", "EP2"), "c": ("application", "EP3")}
    edges = [
        (("application", "EP1"), ("publication", "P1")),
        (("application", "EP2"), ("publication", "P1")),
        (("application", "EP3"), ("publication", "P9")),
    ]
    graph = connected_components(query_nodes, edges)
    assert graph["a"] == graph["b"] != graph["c"]


def test_group_families_links_roles_and_stems():
    linkage = {
        "q1": {"application_id": "EP1", "cited_id": "US1A1", "rejected_id": "EP1A1"},
        "q2": {"application_id": "EP2", "cited_id": "US1B1", "rejected_id": "EP2A1"},
        "q3": {"application_id": "EP3", "cited_id": "US9A1", "rejected_id": "EP3A1"},
    }
    records = {
        "US1A1": {"family": "111"},
        "US1B1": {"family": "222"},
        "EP1A1": {"family": "111"},
        "EP2A1": {"family": "333"},
        "US9A1": {"family": "999"},
        "EP3A1": {"family": "888"},
    }
    components = group_families(linkage, records)
    # US1A1 and US1B1 share the publication stem US1, linking q1 and q2.
    assert components["q1"] == components["q2"]
    assert components["q3"] not in {components["q1"], components["q2"]}
    assert component_sizes(components) == {2: 1, 1: 1}


def test_bootstrap_paired_family_components_is_deterministic():
    components = {"a": "f1", "b": "f1", "c": "f2", "d": "f3"}
    treatment = {"a": 1.0, "b": 0.5, "c": 0.25, "d": 0.0}
    control = {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0}
    first = bootstrap(components, treatment, control, draws=400, seed=11)
    second = bootstrap(components, treatment, control, draws=400, seed=11)
    assert first == second
    assert first["status"] == "VALID"
    assert first["query_count"] == 4 and first["component_count"] == 3
    assert first["effect"] == pytest.approx((1.0 + 0.5 + 0.25) / 4)
    low, high = first["ci95"]
    assert low <= first["effect"] <= high
    assert first["p"] == pytest.approx((1 + (first["p"] * 401 - 1)) / 401)
    assert first["leave_largest_out"] == pytest.approx((0.25 + 0.0) / 2)
    weights = first["component_query_weights"]
    assert sorted(weights.values()) == [1, 1, 2]


def test_bootstrap_edge_cases_and_validation():
    single = bootstrap({"a": "f1", "b": "f1"}, {"a": 1.0, "b": 0.5}, {"a": 0.0, "b": 0.0}, draws=50)
    assert single["status"] == "SINGLE_COMPONENT"
    assert single["ci95"] is None
    empty = bootstrap({"a": "f1"}, {"a": None}, {"a": None}, draws=50)
    assert empty["status"] == "EMPTY_ENDPOINT"
    with pytest.raises(ValueError):
        bootstrap({"a": "f1"}, {"a": 1.0}, {"b": 0.0}, draws=10)
    with pytest.raises(ValueError):
        bootstrap({"a": "f1"}, {"a": math.nan}, {"a": 0.0}, draws=10)
    zero = bootstrap({"a": "f1", "b": "f2"}, {"a": 0.0, "b": 0.0}, {"a": 0.0, "b": 0.0}, draws=50)
    assert zero["status"] == "DEGENERATE_VARIANCE"
