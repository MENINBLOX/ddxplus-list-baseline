"""Write the protocol file from the selection made on validation.

    uv run python -m ddxkb.freeze --selected outputs/validation/selected.json --out FILE

configs/protocol.yaml is the protocol of the paper, made from results/validation/selected.json; the test-split
runners read it and nothing else decides their settings. This tool never overwrites a file, and refuses a selection
made on a part of the validation split. Besides `config_sha256`, the sha256 of the canonical JSON of every other key
(sorted keys, no whitespace, UTF-8), the file holds:

    selected: {path: ..., sha256: ...}
    evaluation_set: T
    manifests: {T: <sha256 of manifests/T.json>, T-dedup: ..., T-streambench: ...}
    subsets: {T-dedup: {available: true, n: ..., rule: ...}, ...}   # what each reporting subset of T holds
    data: {<KB files and train CSV>: <sha256>}
    budgets: [5, 10, 15, 20, 30]
    constants: {...}       # protocol_constants(kb): values the code fixes, compared again before evaluation
    environment: {python: ..., numpy: ..., pandas: ..., numpy_simd: [...]}   # of the selection run
    P1: {alpha: ..., eps: ..., tau: ...}
    P2: {P2-binary: {mode: binary, age_sex: false, lam: ..., tau: ...}, ...one entry per P2 variant}

P1 is the selection; its tau and every P2 entry are fixed, and a selection file holding other values, or a P1
outside the nine candidates, is refused. The constants hold those settings (tau, the sensitivity thresholds,
lambda), the paired comparisons, BED's reported figures and BED's rules with the sha256 of its stats file, and the
disease order the official GTPA@k read (`KB.official_order`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from ddxkb.data import KB_FILES, MANIFEST_DIR, REPO_ROOT, SUBSETS, TRAIN_CSV, Heldout, load_kb, read_manifest
from ddxkb.frequencies import AGE_BIN_EDGES
from ddxkb.kb import KB
from ddxkb.metrics import POSTPROCESS_MASS, SEVERE_BELOW, TIE_RTOL
from ddxkb.policies.baselines import B2_SEEDS
from ddxkb.policies.bayes import EIG_TIE_ATOL
from ddxkb.policies.bed import (
    BED_STATS,
    BED_STATS_SHA256,
    MAX_QUESTIONS,
    STOP_UTILITY,
    UNSEEN,
    UTILITY_TIE_ATOL,
)
from ddxkb.protocol import (
    A2_PRIOR_LAMBDA,
    A3_EPSILONS,
    A4_HIERARCHIES,
    BED_REPORTED_GTPA1,
    BED_REPORTED_IL,
    BUDGETS,
    LADDER,
    MAIN_HIERARCHY,
    MIN_GAIN,
    P1_WIDER,
    P2_LAMBDA,
    P2_VARIANTS,
    SENSITIVITY_HIERARCHY,
    SENSITIVITY_TAUS,
    TAU,
    P1Config,
    P2Config,
    check_fixed,
)
from ddxkb.provenance import file_sha256
from ddxkb.simulator import MAX_IL
from ddxkb.stats import BOOTSTRAP_B, BOOTSTRAP_SEED

FROZEN_CONFIG = "configs/protocol.yaml"
SELECTED = "results/validation/selected.json"
EVALUATION_SET: Heldout = "T"
MANIFESTS: tuple[str, ...] = (EVALUATION_SET, *SUBSETS)
FROZEN_DATA = (*KB_FILES, TRAIN_CSV)
HEADER = "# The protocol of the paper, written by `python -m ddxkb.freeze`. Never edit it by hand.\n"


class FreezeError(RuntimeError):
    pass


def config_digest(config: Mapping[str, Any]) -> str:
    """sha256 of the canonical JSON of every key except `config_sha256`."""
    body = {k: v for k, v in config.items() if k != "config_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def protocol_constants(kb: KB) -> dict[str, Any]:
    """The values fixed in code that the evaluation must run with: the length cap and hierarchy rules, the stop
    threshold with the sensitivity thresholds and the other stop and tie rules, the P2 smoothing, metric and
    interval settings, the disease order of the official metrics over `kb`, the paired comparisons, the ablation,
    baseline and BED settings and BED's reported figures."""
    return {
        "max_il": MAX_IL,
        "hierarchy": str(MAIN_HIERARCHY),
        "sensitivity_hierarchy": str(SENSITIVITY_HIERARCHY),
        "tau": TAU,
        "sensitivity_taus": list(SENSITIVITY_TAUS),
        "p2_lambda": P2_LAMBDA,
        "min_gain": MIN_GAIN,
        "eig_tie_atol": EIG_TIE_ATOL,
        "tie_rtol": TIE_RTOL,
        "postprocess_mass": POSTPROCESS_MASS,
        "severe_below": SEVERE_BELOW,
        "official_disease_order": [kb.diseases[i] for i in kb.official_order],
        "age_bin_edges": list(AGE_BIN_EDGES),
        "bootstrap": {"b": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED},
        "p1_wider": {name: list(values) for name, values in P1_WIDER.items()},
        "ladder": [list(pair) for pair in LADDER],
        "a2_prior_lambda": A2_PRIOR_LAMBDA,
        "a3_epsilons": list(A3_EPSILONS),
        "a4_hierarchies": [str(h) for h in A4_HIERARCHIES],
        "b2_seeds": list(B2_SEEDS),
        "bed": {
            "stats": BED_STATS,
            "stats_sha256": BED_STATS_SHA256,
            "unseen": UNSEEN,
            "stop_utility": STOP_UTILITY,
            "max_questions": MAX_QUESTIONS,
            "utility_tie_atol": UTILITY_TIE_ATOL,
            "reported": {"gtpa1": BED_REPORTED_GTPA1, "il": BED_REPORTED_IL},
        },
    }


def subset_definitions(root: Path) -> dict[str, Any]:
    """What each reporting subset's manifest says it holds: its rule and size, or why it has no row list."""
    out: dict[str, Any] = {}
    for name in SUBSETS:
        manifest = read_manifest(name, root)
        if manifest.get("available", True):
            out[name] = {"available": True, "n": int(manifest["n"]), "rule": str(manifest["selection"]["rule"])}
        else:
            out[name] = {"available": False, "reason": str(manifest["reason"])}
    return out


def frozen_config(root: Path, selected_path: str = SELECTED) -> dict[str, Any]:
    """The protocol of the validation selection at `selected_path`, with its digest."""
    path = root / selected_path
    if not path.exists():
        raise FreezeError(f"{selected_path} does not exist; run the grid stage first")
    selected = json.loads(path.read_text())
    if selected.get("limit") is not None:
        raise FreezeError(f"{selected_path} comes from a smoke run limited to {selected['limit']} rows")
    p1 = P1Config.from_dict(selected["P1"]["config"])
    p2 = {v.name: P2Config.from_dict(selected["P2"][v.name]["config"]) for v in P2_VARIANTS}
    for name, cfg in p2.items():
        if cfg.name != name:
            raise FreezeError(f"{selected_path} lists a {cfg.name} configuration under {name}")
    try:
        check_fixed(p1, list(p2.values()))
    except ValueError as e:
        raise FreezeError(f"{selected_path} does not hold the fixed settings: {e}") from e
    meta = selected["provenance"]
    inputs = meta["inputs"]
    missing = [f for f in FROZEN_DATA if f not in inputs]
    if missing:
        raise FreezeError(f"{selected_path} does not record the sha256 of {missing}")
    absent = [name for name in MANIFESTS if not (root / MANIFEST_DIR / f"{name}.json").exists()]
    if absent:
        raise FreezeError(f"seal {absent} before the freeze")
    config: dict[str, Any] = {
        "selected": {"path": selected_path, "sha256": file_sha256(path)},
        "evaluation_set": EVALUATION_SET,
        "manifests": {name: file_sha256(root / MANIFEST_DIR / f"{name}.json") for name in MANIFESTS},
        "subsets": subset_definitions(root),
        "data": {f: inputs[f] for f in FROZEN_DATA},
        "budgets": list(BUDGETS),
        "constants": protocol_constants(load_kb(root)),
        "environment": dict(meta["environment"]),
        "P1": p1.as_dict(),
        "P2": {name: cfg.as_dict() for name, cfg in p2.items()},
    }
    config["config_sha256"] = config_digest(config)
    return config


def write_frozen(root: Path, selected_path: str = SELECTED, out: str = FROZEN_CONFIG) -> str:
    """Writes the protocol to `out` and returns its digest; an existing file is never overwritten."""
    target = root / out
    if target.exists():
        raise FreezeError(f"{out} exists; a protocol is never overwritten")
    config = frozen_config(root, selected_path)
    text = HEADER + yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    if config_digest(yaml.safe_load(text)) != config["config_sha256"]:
        raise FreezeError("the protocol does not survive a YAML round trip unchanged")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return str(config["config_sha256"])


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ddxkb.freeze", description="Write the frozen protocol.")
    ap.add_argument("--selected", default=SELECTED, help=f"the validation selection (default {SELECTED})")
    ap.add_argument("--out", default=FROZEN_CONFIG, help=f"the protocol file to write (default {FROZEN_CONFIG})")
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root")
    args = ap.parse_args(argv)
    try:
        digest = write_frozen(args.root.resolve(), args.selected, args.out)
    except FreezeError as e:
        raise SystemExit(f"freeze refused: {e}") from e
    print(f"wrote {args.out}; config_sha256 {digest}")


if __name__ == "__main__":
    main()
