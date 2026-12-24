"""Characteristics of the train and validation patients for the manuscript's descriptive table.

    uv run python reference/patient_characteristics.py [--out FILE]

Age, sex, positive evidences per patient (`simulator.positive_codes`, the initial evidence included) and the
severity of the true disease (`severity` of release_conditions.json, 1 most severe). No sealed set is read.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ddxkb.data import REPO_ROOT, Patient, iter_train, load_kb, load_validation, read_release_json, unseal_requested
from ddxkb.kb import KB
from ddxkb.simulator import positive_codes


def describe(kb: KB, patients: Iterable[Patient], severity: dict[str, int]) -> dict[str, Any]:
    ages: list[int] = []
    positives: list[int] = []
    female = 0
    by_severity: Counter[int] = Counter()
    for p in patients:
        ages.append(p.age)
        positives.append(len(positive_codes(kb, p)))
        female += p.sex == "F"
        by_severity[severity[p.pathology]] += 1
    n = len(ages)
    age, pos = np.asarray(ages), np.asarray(positives)

    def quartiles(a: np.ndarray) -> list[float]:
        return [float(x) for x in np.percentile(a, [25, 50, 75])]

    return {
        "n": n,
        "age_quartiles": quartiles(age),
        "female_share": female / n,
        "positive_evidences_quartiles": quartiles(pos),
        "severity_share": {str(k): by_severity[k] / n for k in sorted(by_severity)},
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/patient_characteristics.json")
    args = ap.parse_args(argv)
    if unseal_requested():
        raise RuntimeError("refuses to start with DDXKB_UNSEAL=1 set")
    kb = load_kb()
    conditions, _ = read_release_json()
    severity = {c["cond-name-fr"]: int(c["severity"]) for c in conditions.values()}
    diseases = Counter(severity[d] for d in kb.diseases)
    out = {
        "diseases_by_severity": {str(k): diseases[k] for k in sorted(diseases)},
        "train": describe(kb, iter_train(), severity),
        "validation": describe(kb, load_validation(), severity),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
