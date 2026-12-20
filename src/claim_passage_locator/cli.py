"""Command-line interface: fit, predict and score on a user-supplied FiNE-Patents copy."""

import argparse
import importlib
import json
from pathlib import Path
import sys

from .annotations import DEFAULT_CONFIGURATIONS
from .bootstrap import SEED, bootstrap
from .embedders import load_embedders
from .fine_patents import load_applications, load_gold
from .scoring import group_families, macro_strict_f1, strict_f1
from .selection import FEATURE_SETS, extract_claim, fit_selector, select_locators


class FileAnnotationProvider:
    """Serve precomputed annotation outputs from a JSON file.

    The file maps a cited publication number (or "*") to a mapping from
    configuration name to a FiNE-style feature list or {"parsed": false}.
    """

    def __init__(self, path: Path):
        self.data = json.loads(Path(path).read_bytes().decode("utf-8"))

    def annotate(self, claim: str, document: dict) -> dict:
        publication = document.get("publication_number")
        return self.data.get(publication, self.data.get("*", {}))


def load_provider(args):
    if getattr(args, "annotation_plugin", None):
        module_name, factory_name = args.annotation_plugin.split(":", 1)
        return getattr(importlib.import_module(module_name), factory_name)()
    if getattr(args, "annotations", None):
        return FileAnnotationProvider(args.annotations)
    return None


def make_embedders(args):
    return load_embedders(
        getattr(args, "embedder", "hashing"),
        device=getattr(args, "device", None),
        cache_dir=getattr(args, "cache_dir", None),
        local_files_only=getattr(args, "local_files_only", False),
    )


def extract_all(applications, args, provider):
    embedders = make_embedders(args)
    cases = {}
    for index, application in enumerate(applications, 1):
        if not application.claim.strip():
            continue
        cases[application.application_id] = extract_claim(
            application.application_id, application.claim, application.document, embedders,
            annotation_provider=provider,
            annotation_configs=getattr(args, "annotation_configs", DEFAULT_CONFIGURATIONS),
        )
        if index % 25 == 0:
            print(f"extracted {index}/{len(applications)}", file=sys.stderr, flush=True)
    return cases


def command_fit(args):
    applications = load_applications(args.data, args.split)
    provider = load_provider(args)
    cases = extract_all(applications, args, provider)
    by_id = {application.application_id: application for application in applications}
    gold = {key: load_gold(by_id[key]) for key in cases}
    fit = fit_selector(list(cases.values()), gold, args.feature_set,
                       annotation_configs=DEFAULT_CONFIGURATIONS)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fit, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"fit {len(cases)} claims, {fit['features'].__len__()} features -> {out}")
    return 0


def command_predict(args):
    fit = json.loads(Path(args.fit).read_bytes().decode("utf-8"))
    feature_set = fit.get("feature_set") or args.feature_set
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set in fit: {feature_set}")
    applications = load_applications(args.data, args.split)
    provider = load_provider(args)
    cases = extract_all(applications, args, provider)
    predictions = {}
    for key, case in cases.items():
        locators = select_locators(case, fit, feature_set)
        predictions[key] = [[kind, number] for kind, number in locators]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": args.split,
        "feature_set": feature_set,
        "predictions": predictions,
    }
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"predicted {len(predictions)} claims -> {out}")
    return 0


def load_components(path: Path, applications) -> dict:
    if path is None:
        return {application.application_id: application.application_id for application in applications}
    raw = json.loads(Path(path).read_bytes().decode("utf-8"))
    if "linkage" in raw and "records" in raw:
        components = group_families(raw["linkage"], raw["records"])
        mapping = {}
        for key, component in components.items():
            app_id = raw["linkage"][key]["application_id"]
            mapping[app_id] = component
        return mapping
    return {str(key): str(value) for key, value in raw.items()}


def command_score(args):
    applications = load_applications(args.data, args.split)
    by_id = {application.application_id: application for application in applications}
    payload = json.loads(Path(args.predictions).read_bytes().decode("utf-8"))
    predictions = payload.get("predictions", payload)
    gold = {}
    for app_id in by_id:
        gold[app_id] = load_gold(by_id[app_id])
    predictions = {key: [tuple(locator) for locator in value] for key, value in predictions.items()}
    scores = {
        key: strict_f1(gold[key], predictions.get(key, ()))
        for key in gold if gold[key] and key in predictions
    }
    macro, evaluable = macro_strict_f1(
        {key: gold[key] for key in predictions if key in gold},
        {key: predictions[key] for key in predictions},
        points=True,
    )
    report = {
        "split": args.split,
        "claims_with_predictions": len(predictions),
        "evaluable_claims": evaluable,
        "empty_gold_claims": sum(not bool(value) for value in gold.values()),
        "strict_claim_f1_points": macro,
        "per_claim": {key: value for key, value in sorted(scores.items())},
    }
    if args.baseline:
        baseline_payload = json.loads(Path(args.baseline).read_bytes().decode("utf-8"))
        baseline = baseline_payload.get("predictions", baseline_payload)
        baseline = {key: [tuple(locator) for locator in value] for key, value in baseline.items()}
        treatment_scores = {key: strict_f1(gold[key], predictions.get(key, ())) for key in scores}
        control_scores = {key: strict_f1(gold[key], baseline.get(key, ())) for key in scores}
        components = load_components(Path(args.components) if args.components else None, applications)
        result = bootstrap(components, treatment_scores, control_scores,
                           seed=args.seed, draws=args.draws)
        report["paired_vs_baseline"] = {
            "effect_points": None if result["effect"] is None else 100 * result["effect"],
            "ci95_points": None if result["ci95"] is None else [100 * value for value in result["ci95"]],
            "p": result["p"], "status": result["status"],
            "query_count": result["query_count"], "component_count": result["component_count"],
            "draws": result["draws_requested"], "seed": result["seed"],
        }
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8", newline="\n")
        print(f"score written -> {out}")
    else:
        print(text)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="claim-passage-locator",
        description="Select examiner-cited passages in a supplied prior-art patent. Decision support only.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub):
        sub.add_argument("--data", type=Path, required=True, help="path to an extracted FiNE-Patents copy")
        sub.add_argument("--split", choices=("train", "val", "test"), required=True)
        sub.add_argument("--embedder", default="hashing",
                         help="hashing, huggingface, or module:factory returning (q, anticipate, e8b)")
        sub.add_argument("--device", default=None)
        sub.add_argument("--cache-dir", default=None)
        sub.add_argument("--local-files-only", action="store_true")
        sub.add_argument("--annotations", type=Path, default=None,
                         help="JSON file of precomputed annotation outputs")
        sub.add_argument("--annotation-plugin", default=None,
                         help="module:factory returning an object with annotate(claim, document)")

    fit = subparsers.add_parser("fit", help="extract features and fit a selector on labelled claims")
    add_common(fit)
    fit.add_argument("--feature-set", choices=FEATURE_SETS, default="matched_lexical")
    fit.add_argument("--output", type=Path, required=True)
    fit.set_defaults(handler=command_fit)

    predict = subparsers.add_parser("predict", help="decode a frozen fit on a split")
    add_common(predict)
    predict.add_argument("--fit", type=Path, required=True)
    predict.add_argument("--feature-set", choices=FEATURE_SETS, default=None)
    predict.add_argument("--output", type=Path, required=True)
    predict.set_defaults(handler=command_predict)

    score = subparsers.add_parser("score", help="strict claim-level macro F1 and paired bootstrap")
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--split", choices=("train", "val", "test"), required=True)
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--baseline", type=Path, default=None)
    score.add_argument("--components", type=Path, default=None,
                       help="JSON mapping application to component, or {linkage, records} for family grouping")
    score.add_argument("--draws", type=int, default=10_000)
    score.add_argument("--seed", type=int, default=SEED)
    score.add_argument("--output", type=Path, default=None)
    score.set_defaults(handler=command_score)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except Exception as error:  # concise CLI error without echoing data payloads
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
