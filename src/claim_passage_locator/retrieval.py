"""Model-independent retrieval kernels and claim limitation spans."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
import math
import re

POOL_DEPTH = 100
TOKEN = re.compile(r"[^\W_]+")
SPAN_BOUNDARY = re.compile(
    r";|\r\n|[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]|(?=\bwherein\b)", re.IGNORECASE
)


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def lexical_prefix(text: str, offsets) -> tuple[str, bool]:
    """Use offsets from a fast tokenizer, with special tokens disabled."""
    if len(offsets) <= 512:
        return text, False
    return text[: offsets[511][1]], True


def ordered(scores: dict, limit: int | None = None) -> list[tuple[str, float]]:
    if any(not math.isfinite(score) for score in scores.values()):
        raise ValueError("non-finite score")
    ids = sorted(scores, key=lambda key: (-scores[key], key.encode("utf-8")))
    return [(key, float(scores[key])) for key in ids[:limit]]


class BM25:
    """Okapi BM25 with k1=1.2 and b=0.75 over a fixed passage set."""

    def __init__(self, documents: dict[str, str]):
        self.lengths = {}
        self.postings = defaultdict(dict)
        for key, document in documents.items():
            terms = tokens(document)
            self.lengths[key] = len(terms)
            for term, count in Counter(terms).items():
                self.postings[term][key] = count
        self.average = sum(self.lengths.values()) / len(self.lengths) if self.lengths else 0.0

    def rank(self, query: str, *, limit: int | None = None, exclude: str | None = None):
        lengths = self.lengths
        excluded = exclude in lengths
        size = len(lengths) - excluded
        scores = dict.fromkeys((key for key in lengths if key != exclude), 0.0)
        if not size:
            return []
        average = (self.average * len(lengths) - lengths.get(exclude, 0)) / size
        for term in sorted(set(tokens(query))):
            posting = self.postings.get(term, {})
            df = len(posting) - (exclude in posting)
            if not df:
                continue
            idf = math.log1p((size - df + 0.5) / (df + 0.5))
            for key, tf in posting.items():
                if key != exclude:
                    norm = 1.2 * (0.25 + 0.75 * lengths[key] / average)
                    scores[key] += idf * tf * 2.2 / (tf + norm)
        return ordered(scores, limit)


def hybrid(lexical, dense, depth: int):
    """Reciprocal rank fusion with k=60 over the first `depth` entries of each ranking."""
    scores = defaultdict(Fraction)
    for ranking in (lexical, dense):
        ids = [key for key, _ in ranking[:depth]]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate stage candidate")
        for rank, key in enumerate(ids, 1):
            scores[key] += Fraction(1, 60 + rank)
    return ordered(scores, depth)


@dataclass(frozen=True)
class Span:
    text: str
    offsets: tuple[tuple[int, int], ...]


def split_limitations(claim: str, *, offset: int = 0) -> tuple[Span, ...]:
    """Split a claim into at most eight limitation spans."""
    spans = []
    start = 0
    for match in SPAN_BOUNDARY.finditer(claim):
        _add_span(spans, claim, start, match.start(), offset)
        start = match.end()
    _add_span(spans, claim, start, len(claim), offset)
    if len(spans) > 8:
        tail = spans[7:]
        return (*spans[:7], Span(" ".join(span.text for span in tail),
                                 tuple(pair for span in tail for pair in span.offsets)))
    return tuple(spans)


def _add_span(spans, source, start, end, offset):
    raw = source[start:end]
    if trimmed := raw.strip():
        leading = len(raw) - len(raw.lstrip())
        begin = start + leading + offset
        spans.append(Span(trimmed, ((begin, begin + len(trimmed)),)))


def soft_minimum(probabilities) -> float:
    values = tuple(probabilities)
    if not values or any(not 0.0 <= p <= 1.0 for p in values):
        raise ValueError("soft minimum requires at least one probability in [0, 1]")
    minimum = min(values)
    mean = math.fsum(math.exp(-(value - minimum) / 0.1) for value in values) / len(values)
    return minimum - 0.1 * math.log(mean)
