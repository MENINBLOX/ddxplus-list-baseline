"""The exploratory analyses (`ddxkb.posthoc`) on T, the official test split.

    DDXKB_UNSEAL=1 uv run python -m ddxkb.run_posthoc --workers N

It uses the settings of configs/protocol.yaml and the conditions of `run_eval.check_gates`, and writes
bed_official.json and off_list.json beside the outputs of `run_eval`. Its P1, P2-binary, P2-value and B-BED runs must
equal those of `run_eval` patient by patient before anything is written.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ddxkb.data import KB_FILES, MANIFEST_DIR, REPO_ROOT, load_heldout, load_kb, read_manifest
from ddxkb.evaluation import report, write_json
from ddxkb.experiment import BED_MAIN, STORED_RESULTS, Context, in_stored_results, provenance, utc_now
from ddxkb.freeze import EVALUATION_SET
from ddxkb.posthoc import OFF_LIST_MAIN, bed_official_suite, off_list_suite
from ddxkb.run_dev import check_reproduced
from ddxkb.run_eval import OUTPUT_DIR, GateError, check_gates, policies
from ddxkb.runner import worker_pool

OUTPUTS = ("bed_official.json", "off_list.json")

logger = logging.getLogger(__name__)


def run(config: Mapping[str, Any], root: Path, out: Path, workers: int) -> None:
    if in_stored_results(root, out):
        raise GateError(f"{out} is inside {STORED_RESULTS}/, the results of the paper, which are never written")
    if not (out / "main.json").exists():
        raise GateError(f"{out} holds no run of ddxkb.run_eval; run it first")
    if any((out / name).exists() for name in OUTPUTS):
        raise GateError(f"results exist at {out}")
    p1, p2, _ = policies(config)
    [value] = [cfg for cfg in p2 if cfg.name == "P2-value"]
    with worker_pool(workers) as pool:
        started_utc, started = utc_now(), time.perf_counter()
        ctx = Context(root, load_kb(root), load_heldout(EVALUATION_SET, root), EVALUATION_SET, out, pool, workers)
        for relative in (*KB_FILES, str(read_manifest(EVALUATION_SET, root)["csv"])):
            ctx.record_input(relative)
        ctx.record_input(f"{MANIFEST_DIR}/{EVALUATION_SET}.json")
        bed_entries, bed = bed_official_suite(ctx, value)
        off_entries, clean = off_list_suite(ctx, p1, p2)
        reproduces = {
            "B-BED": check_reproduced(
                ctx, None, "B-BED", bed, bed_entries["B-BED"], "baselines.json", "B-BED", BED_MAIN
            ),
            **{
                name: check_reproduced(ctx, None, name, clean[name], report(clean[name]), "main.json", name)
                for name in OFF_LIST_MAIN
            },
        }
        meta = {
            **provenance(ctx, f"posthoc {EVALUATION_SET}", started_utc, started, 0),
            "protocol_sha256": config["config_sha256"],
        }
    for name, entries in (("bed_official", bed_entries), ("off_list", off_entries)):
        write_json(out / f"{name}.json", {**entries, "reproduces": reproduces, "provenance": meta})


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ddxkb.run_posthoc", description="The exploratory analyses on T.")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None, help=f"the directory of the run_eval run (default {OUTPUT_DIR})")
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = args.root.resolve()
    try:
        out = args.out.resolve() if args.out is not None else root / OUTPUT_DIR
        run(check_gates(root), root, out, args.workers)
    except GateError as e:
        raise SystemExit(f"run_posthoc refused: {e}") from e


if __name__ == "__main__":
    main()
