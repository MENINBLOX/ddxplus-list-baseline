"""The evaluation on T, the whole official test split, with the settings of configs/protocol.yaml.

    DDXKB_UNSEAL=1 uv run python -m ddxkb.run_eval --workers N

The test split stays unread by default: the run starts only with DDXKB_UNSEAL=1 set. It also refuses to start unless

- configs/protocol.yaml matches the `config_sha256` it records;
- the P1 and P2 configurations are those of the validation selection it names, hold the fixed settings of this code
  (tau, and lambda for P2), and P1 is one of the nine candidates;
- the manifests, the KB files, the train and test CSVs and BED's stats file are the ones the protocol names;
- the code holds the protocol's constants.

Another Python, numpy or pandas than the protocol's is logged, not refused: only the order numpy gives to exact ties,
which the official GTPA@k reads, may depend on it.

The run writes into the output directory: main.json (P1 and the P2 variants with curves, each P2 against P1, each
policy's stop at the sensitivity thresholds, and the five factor-by-factor comparisons, B-BED's included),
baselines.json (B0, B1, B2, B6 and B-BED; B-BED also against P2-value, with its answer differences from the
protocol's oracle and its differences from BED's reported figures), hierarchy.json (the main policies under CASANDE's
implicit answers, against their main runs), properties.json (KB violations and set-inclusion uniqueness) and
patient-level files under patients/. Every summary also holds the report of each reporting subset of T (T-dedup,
T-streambench) cut from the same run. An existing result is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from ddxkb.audit import support_audit
from ddxkb.data import (
    KB_FILES,
    MANIFEST_DIR,
    REPO_ROOT,
    SUBSETS,
    load_heldout,
    load_kb,
    read_manifest,
    subset_rows,
    unseal_requested,
)
from ddxkb.evaluation import write_json
from ddxkb.experiment import (
    STORED_RESULTS,
    Context,
    baseline_suite,
    bed_suite,
    hierarchy_suite,
    in_stored_results,
    main_suite,
    provenance,
    utc_now,
)
from ddxkb.freeze import EVALUATION_SET, FROZEN_CONFIG, FROZEN_DATA, MANIFESTS, config_digest, protocol_constants
from ddxkb.policies.bed import BED_STATS, BED_STATS_SHA256
from ddxkb.protocol import CURVE, P2_VARIANTS, P1Config, P2Config, check_fixed
from ddxkb.provenance import environment, file_sha256
from ddxkb.runner import worker_pool

OUTPUT_DIR = "outputs/test"

logger = logging.getLogger(__name__)


class GateError(RuntimeError):
    pass


def check_gates(root: Path) -> dict[str, Any]:
    """The protocol of configs/protocol.yaml, once every condition of the module docstring holds; GateError
    otherwise."""
    if not unseal_requested():
        raise GateError("DDXKB_UNSEAL=1 is not set")
    path = root / FROZEN_CONFIG
    if not path.exists():
        raise GateError(f"{FROZEN_CONFIG} does not exist")
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise GateError(f"{FROZEN_CONFIG} is not a mapping")
    if config.get("config_sha256") != config_digest(config):
        raise GateError(f"{FROZEN_CONFIG} does not match its recorded config_sha256")
    _check_selection(root, config)
    policies(config)
    if config["evaluation_set"] != EVALUATION_SET:
        raise GateError(f"the protocol evaluates {config['evaluation_set']}, this runner {EVALUATION_SET}")
    for name in MANIFESTS:
        if file_sha256(root / MANIFEST_DIR / f"{name}.json") != config["manifests"][name]:
            raise GateError(f"the {name} manifest is not the one the protocol names")
    manifest = read_manifest(EVALUATION_SET, root)
    if file_sha256(root / str(manifest["csv"])) != manifest["csv_sha256"]:
        raise GateError(f"{manifest['csv']} is not the file the {EVALUATION_SET} manifest was made from")
    for relative in FROZEN_DATA:
        if file_sha256(root / relative) != config["data"][relative]:
            raise GateError(f"{relative} is not the file the validation run read")
    if not (root / BED_STATS).exists() or file_sha256(root / BED_STATS) != BED_STATS_SHA256:
        raise GateError(f"{BED_STATS} is not BED's stats file")
    if config["constants"] != protocol_constants(load_kb(root)):
        raise GateError("the code no longer holds the constants of the protocol")
    if config["environment"] != environment():
        logger.warning("this environment %s is not the paper's %s", environment(), config["environment"])
    return config


def _check_selection(root: Path, config: Mapping[str, Any]) -> None:
    selected_path = root / str(config["selected"]["path"])
    if not selected_path.exists() or file_sha256(selected_path) != config["selected"]["sha256"]:
        raise GateError(f"{config['selected']['path']} is not the selection the protocol was frozen from")
    selected = json.loads(selected_path.read_text())
    if selected["limit"] is not None:
        raise GateError(f"{config['selected']['path']} comes from a smoke run")
    if config["P1"] != selected["P1"]["config"]:
        raise GateError("the protocol's P1 is not the selected one")
    for v in P2_VARIANTS:
        if config["P2"][v.name] != selected["P2"][v.name]["config"]:
            raise GateError(f"the protocol's {v.name} is not the selected one")
    p1 = P1Config.from_dict(selected["P1"]["config"])
    p2 = [P2Config.from_dict(selected["P2"][v.name]["config"]) for v in P2_VARIANTS]
    try:
        check_fixed(p1, p2)
    except ValueError as e:
        raise GateError(f"{config['selected']['path']} does not hold the fixed settings of this code: {e}") from e


def policies(config: Mapping[str, Any]) -> tuple[P1Config, list[P2Config], tuple[int, ...]]:
    p1 = P1Config.from_dict(config["P1"])
    p2 = [P2Config.from_dict(config["P2"][v.name]) for v in P2_VARIANTS]
    for v, cfg in zip(P2_VARIANTS, p2, strict=True):
        if cfg.name != v.name:
            raise GateError(f"the protocol lists a {cfg.name} configuration under {v.name}")
    budgets = tuple(int(b) for b in config["budgets"])
    if not budgets or not set(budgets) <= set(CURVE) or list(budgets) != sorted(set(budgets)):
        raise GateError(f"budgets {budgets} must rise strictly within 0-{CURVE[-1]}")
    return p1, p2, budgets


def reporting_subsets(root: Path) -> tuple[dict[str, frozenset[int]], dict[str, Any]]:
    """The subsets with a row list, and what every subset manifest says (n, or why there is no list)."""
    rows: dict[str, frozenset[int]] = {}
    described: dict[str, Any] = {}
    for name in SUBSETS:
        found = subset_rows(name, root)
        if found is None:
            described[name] = {"available": False, "reason": read_manifest(name, root)["reason"]}
        else:
            rows[name] = found
            described[name] = {"available": True, "n": len(found)}
    return rows, described


def evaluate(config: Mapping[str, Any], root: Path, out: Path, workers: int) -> None:
    """Every policy, baseline, budget curve and dataset property of the protocol on T in one run, with the
    reporting subsets cut from it."""
    name = EVALUATION_SET
    if in_stored_results(root, out):
        raise GateError(f"{out} is inside {STORED_RESULTS}/, the results of the paper, which are never written")
    if (out / "main.json").exists():
        raise GateError(f"results exist at {out}; a rerun goes to a new --out")
    p1, p2, budgets = policies(config)
    kb = load_kb(root)
    subsets, described = reporting_subsets(root)
    stamp = {"protocol_sha256": config["config_sha256"]}
    with worker_pool(workers) as pool:
        started_utc, started = utc_now(), time.perf_counter()
        patients = load_heldout(name, root)
        ctx = Context(root, kb, patients, name, out, pool, workers)
        manifest = read_manifest(name, root)
        for relative in (*KB_FILES, str(manifest["csv"])):
            ctx.record_input(relative)
        for subset in MANIFESTS:
            ctx.record_input(f"{MANIFEST_DIR}/{subset}.json")
        audit = support_audit(kb, patients)
        patients_dir = ctx.out / "patients"
        main, runs = main_suite(ctx, p1, p2, budgets, patients_dir=patients_dir, subsets=subsets, sensitivity=True)
        baselines = baseline_suite(ctx, p1, p2, runs, budgets, subsets=subsets)
        baselines["B-BED"] = bed_suite(ctx, runs, budgets, patients_dir=patients_dir, subsets=subsets)
        # main.json holds every comparison of the ladder, B-BED's from the run of the baselines.
        main["ladder"].update(baselines["B-BED"]["ladder"])
        hierarchy = hierarchy_suite(ctx, p1, p2, runs, budgets, subsets=subsets)
        meta = {**provenance(ctx, f"eval {name}", started_utc, started, 0), **stamp, "subsets": described}
        write_json(ctx.out / "main.json", {"set": name, **main, "provenance": meta})
        write_json(ctx.out / "baselines.json", {"set": name, **baselines, "provenance": meta})
        write_json(ctx.out / "hierarchy.json", {"set": name, **hierarchy, "provenance": meta})
        write_json(ctx.out / "properties.json", {"set": name, **audit.summary(), "provenance": meta})


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ddxkb.run_eval", description="The evaluation run on T.")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None, help=f"output directory (default {OUTPUT_DIR})")
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = args.root.resolve()
    out = args.out.resolve() if args.out is not None else root / OUTPUT_DIR
    try:
        evaluate(check_gates(root), root, out, args.workers)
    except GateError as e:
        raise SystemExit(f"run_eval refused: {e}") from e


if __name__ == "__main__":
    main()
