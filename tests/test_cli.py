import json
from pathlib import Path

from claim_passage_locator.cli import main
from claim_passage_locator.fine_patents import load_applications


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def make_fine_copy(root: Path):
    apps = {
        "EP00000001": {
            "split": "train",
            "document": {
                "publication_number": "US1111111A1",
                "title": "Sensor device",
                "abstract": "A device comprising a sensor and a controller.",
                "claims": ["A device comprising a sensor and a controller configured to log data."],
                "description": ["The device includes a sensor.", "The controller stores measurements."],
            },
            "claim": "A device comprising a sensor and a controller configured to log data.",
            "gold": [["paragraph", 1]],
        },
        "EP00000002": {
            "split": "train",
            "document": {
                "publication_number": "US2222222A1",
                "title": "Sensor array",
                "abstract": "A sensor arrangement with a controller.",
                "claims": ["A sensor arrangement comprising a controller."],
                "description": ["A sensor is connected to a controller.", "The controller records values."],
            },
            "claim": "A sensor arrangement comprising a controller.",
            "gold": [["paragraph", 2]],
        },
        "EP00000003": {
            "split": "val",
            "document": {
                "publication_number": "US3333333A1",
                "title": "Logging device",
                "abstract": "A device comprising a sensor and a controller.",
                "claims": ["A device comprising a sensor and a controller."],
                "description": ["A sensor detects values.", "A controller logs the values."],
            },
            "claim": "A device comprising a sensor and a controller.",
            "gold": [["paragraph", 1]],
        },
    }
    for app, data in apps.items():
        folder = root / "data" / "packaged" / app
        write_json(folder / "metadata.json", {"split": data["split"], "include_versions": ["rejected", "granted"]})
        write_json(folder / "cited_patent.json", data["document"])
        write_json(folder / "rejected_patent.json", {
            "publication_number": app + "A1", "title": "Query", "abstract": "Query abstract",
            "claims": [data["claim"]], "description": ["Query description."],
        })
        write_json(folder / "breakdown.json", {"breakdown": [{"feature": "f", "prior_art_passages": [
            {"reference": locator} for locator in data["gold"]
        ]}]})
    return apps


def test_fine_copy_loader_and_cli_end_to_end(tmp_path):
    make_fine_copy(tmp_path / "fine")
    train = load_applications(tmp_path / "fine", "train")
    assert [app.application_id for app in train] == ["EP00000001", "EP00000002"]
    assert train[0].document["publication_number"] == "US1111111A1"

    fit_path = tmp_path / "fit.json"
    predictions_path = tmp_path / "predictions.json"
    baseline_path = tmp_path / "baseline.json"
    score_path = tmp_path / "score.json"

    assert main(["fit", "--data", str(tmp_path / "fine"), "--split", "train",
                 "--embedder", "hashing", "--feature-set", "matched_lexical",
                 "--output", str(fit_path)]) == 0
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    assert fit["feature_set"] == "matched_lexical"
    assert len(fit["features"]) == len(fit["slopes"]) == 39

    assert main(["predict", "--data", str(tmp_path / "fine"), "--split", "val",
                 "--embedder", "hashing", "--fit", str(fit_path),
                 "--output", str(predictions_path)]) == 0
    payload = json.loads(predictions_path.read_text(encoding="utf-8"))
    assert set(payload["predictions"]) == {"EP00000003"}
    assert all(isinstance(locator, list) and len(locator) == 2 for locator in payload["predictions"]["EP00000003"])

    write_json(baseline_path, {"predictions": {"EP00000003": [["paragraph", 2]]}})
    components_path = tmp_path / "components.json"
    write_json(components_path, {"EP00000003": "family-1"})
    assert main(["score", "--data", str(tmp_path / "fine"), "--split", "val",
                 "--predictions", str(predictions_path), "--baseline", str(baseline_path),
                 "--components", str(components_path), "--draws", "50",
                 "--output", str(score_path)]) == 0
    report = json.loads(score_path.read_text(encoding="utf-8"))
    assert report["evaluable_claims"] == 1
    assert report["strict_claim_f1_points"] is not None
    assert report["paired_vs_baseline"]["status"] == "SINGLE_COMPONENT"
