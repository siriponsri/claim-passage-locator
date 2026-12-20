"""Document projections, locators and claim feature fragments."""

import re

KINDS = ("abstract", "claim", "paragraph")

INSTRUCTIONS = {
    "fine": (
        "Retrieve a passage in the supplied prior-art patent that discloses "
        "technical features of the patent claim."
    ),
}

WHOLE_QUERY_PREFIX = f"Instruct: {INSTRUCTIONS['fine']}\nQuery: "
FEATURE_QUERY_PREFIX = (
    "Instruct: Given a feature of a patent claim, retrieve relevant "
    "passages from a prior art patent that disclose the feature.\nQuery: "
)


def project_passages(cited: dict):
    """Project abstract, claims and description into slot-addressed passages.

    Slots are assigned in canonical order (abstract, claims, paragraphs).
    Identical text at separate locators keeps separate slots.
    """
    slots, locators = {}, {}
    candidates = [("abstract", None, cited.get("abstract"))]
    for kind, field in (("claim", "claims"), ("paragraph", "description")):
        candidates.extend((kind, index, text) for index, text in enumerate(cited.get(field) or [], 1))
    for kind, number, text in candidates:
        if text and text.strip():
            slot = f"p{len(slots):08x}"
            slots[slot] = text
            locators[slot] = (kind, number)
    return slots, locators


def s0_passages(document: dict) -> dict:
    """Available passages in the upstream order used for fragment retrieval."""
    candidates = {
        (kind, index): text
        for kind, field in (("paragraph", "description"), ("claim", "claims"))
        for index, text in enumerate(document.get(field) or [], 1)
        if text
    }
    if document.get("abstract") is not None:
        candidates["abstract", None] = document["abstract"]
    return candidates


def locator_key(locator):
    kind, number = locator
    return {"paragraph": 0, "claim": 1, "abstract": 2}[kind], number or 0


def feature_fragments(claim: str) -> list[str]:
    """Split a claim at semicolons and line breaks; keep fragments over 20 characters."""
    return [raw.strip() for raw in re.split(r"[;\n]", claim) if len(raw) > 20]


def feature_queries(claim: str) -> list[str]:
    return [FEATURE_QUERY_PREFIX + raw.strip() for raw in re.split(r"[;\n]", claim) if len(raw) > 20]


def normalize_publication(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())
