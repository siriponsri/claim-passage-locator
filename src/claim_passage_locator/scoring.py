"""Strict claim-level coverage, macro F1 and family-component helpers."""

from collections import Counter, defaultdict
import hashlib
import json
import math
import re

from .passages import KINDS, normalize_publication

ROLES = ("rejected_id", "cited_id")


def gold_from_breakdown(breakdown: dict) -> frozenset:
    """Distinct examiner-linked (kind, number) locators across claim features."""
    refs = set()
    for feature in breakdown.get("breakdown") or ():
        for passage in feature.get("prior_art_passages") or ():
            kind, number = passage["reference"]
            if kind not in KINDS or (number is not None and type(number) is not int):
                raise ValueError("unexpected gold locator")
            refs.add((kind, number))
    return frozenset(refs)


def strict_f1(gold, predicted) -> float | None:
    """2|A ∩ G| / (|A| + |G|); duplicates collapse; None when the reference set is empty."""
    gold = set(gold)
    if not gold:
        return None
    predicted = set(predicted)
    hits = len(gold & predicted)
    return 2 * hits / (len(gold) + len(predicted))


def strict_recall_at_5(predicted, gold) -> float | None:
    gold = set(gold)
    if not gold:
        return None
    return len(set(list(predicted)[:5]) & gold) / len(gold)


def macro_strict_f1(gold_by_key: dict, predictions_by_key: dict, *, points: bool = False):
    """Average strict F1 over evaluable claims (nonempty gold set)."""
    keys = [key for key in gold_by_key if gold_by_key[key]]
    if not keys:
        return None, 0
    values = [strict_f1(gold_by_key[key], predictions_by_key.get(key, ())) for key in keys]
    mean = math.fsum(values) / len(values)
    return (100 * mean if points else mean), len(keys)


def connected_components(query_nodes: dict, edges) -> dict:
    """Group shared nodes into connected components; query nodes map to their root."""
    parents = {}

    def root(node):
        parents.setdefault(node, node)
        while node != parents[node]:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    for left, right in edges:
        left, right = root(left), root(right)
        smaller, larger = sorted((left, right))
        parents[larger] = smaller
    return {key: root(node) for key, node in query_nodes.items()}


def expanded_legacy_wo(pub: str):
    """Translate the five-digit serial and two-digit year used before July 2002."""
    match = re.fullmatch(r"WO([0-9]{2})([0-9]{5})([A-Z][0-9]?)", pub)
    if not match:
        return None
    year, serial, kind = match.groups()
    year = int(year)
    if not (78 <= year <= 99 or 0 <= year <= 2):
        return None
    full_year = year + (1900 if year >= 78 else 2000)
    return f"WO{full_year}{serial.zfill(6)}{kind}"


def group_families(linkage: dict, records: dict) -> dict:
    """Group claims into linked family components from supplied publication records.

    `linkage` maps claim key to a row with application_id, cited_id and rejected_id.
    `records` maps normalized publication number to a record with a Google Patents
    family ID under key `family`; it may carry `normalized_publication` to map a
    legacy publication alias.
    """
    nodes, edges = {}, []
    for key, row in linkage.items():
        app = nodes[key] = ("application", row["application_id"])
        for role in ROLES:
            pub = normalize_publication(row[role])
            normalized = records[pub].get("normalized_publication", pub) if pub in records else pub
            node = ("publication", normalized)
            stem = normalized[:-2] if normalized[-1].isdigit() else normalized[:-1]
            family = records[pub]["family"] if pub in records else f"missing:{normalized}"
            edges.extend(((app, node), (node, ("publication_stem", stem)), (node, ("family", family))))
    graph = connected_components(nodes, edges)
    members = defaultdict(list)
    for key, component in graph.items():
        members[component].append(f"{linkage[key]['application_id']}:1")
    return {
        key: hashlib.sha256(
            json.dumps(sorted(members[component]), ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        for key, component in graph.items()
    }


def component_sizes(components: dict) -> dict:
    return dict(Counter(Counter(components.values()).values()))
