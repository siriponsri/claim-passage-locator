"""Read a user-supplied FiNE-Patents copy (public release, CC BY 4.0).

The public archive unpacks to `data/packaged/<application>/` with metadata.json,
cited_patent.json, rejected_patent.json and breakdown.json. This module never
redistributes data and reads judgments only in `load_gold`.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import re

from .scoring import gold_from_breakdown

APP_ID = re.compile(r"EP[0-9]{8}")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Application:
    application_id: str
    split: str
    claim: str
    document: dict
    cited_id: str
    rejected_id: str
    directory: Path


def _json(path: Path):
    return json.loads(path.read_bytes().decode("utf-8"))


def discover(root: Path) -> list[Path]:
    root = Path(root)
    for candidate in (root / "data" / "packaged", root / "packaged", root):
        if candidate.is_dir() and any(APP_ID.fullmatch(child.name) for child in candidate.iterdir() if child.is_dir()):
            return sorted(child for child in candidate.iterdir() if child.is_dir() and APP_ID.fullmatch(child.name))
    raise FileNotFoundError(f"no packaged FiNE-Patents application directories under {root}")


def metadata(directory: Path) -> dict:
    path = directory / "metadata.json"
    return _json(path) if path.is_file() else {}


def load_applications(root: Path, split: str) -> list[Application]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    applications = []
    for directory in discover(root):
        meta = metadata(directory)
        if meta.get("split") != split:
            continue
        versions = meta.get("include_versions")
        if versions is not None and "rejected" not in versions:
            continue
        rejected_path = directory / "rejected_patent.json"
        cited_path = directory / "cited_patent.json"
        if not rejected_path.is_file() or not cited_path.is_file():
            continue
        rejected = _json(rejected_path)
        cited = _json(cited_path)
        claims = rejected.get("claims") or []
        claim = claims[0] if claims and isinstance(claims[0], str) else ""
        document = {
            "title": cited.get("title") or "",
            "abstract": cited.get("abstract"),
            "description": cited.get("description") or [],
            "claims": cited.get("claims") or [],
            "publication_number": cited.get("publication_number"),
        }
        applications.append(Application(
            application_id=directory.name,
            split=split,
            claim=claim,
            document=document,
            cited_id=cited.get("publication_number") or "",
            rejected_id=rejected.get("publication_number") or "",
            directory=directory,
        ))
    return applications


def load_gold(application: Application) -> frozenset:
    path = application.directory / "breakdown.json"
    if not path.is_file():
        return frozenset()
    return gold_from_breakdown(_json(path))
