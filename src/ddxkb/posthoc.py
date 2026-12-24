"""Exploratory analyses designed after the main results, over any patient set.

`bed_official_suite` answers BED by the protocol's rules and exchanges the stop conditions of BED and P2;
`off_list_suite` adds positive evidences outside the list of the true disease to each record. `run_dev` runs both on
validation and `run_posthoc` once on T. No configuration is chosen from their results.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ddxkb.data import Patient
from ddxkb.evaluation import Scored, compare, report
from ddxkb.experiment import Context, ladder_rung, protocol_of, rung_name
from ddxkb.kb import KB, BoolArray
from ddxkb.policies.bed import BED_STATS, OFFICIAL_NEGATIVES, STOP_UTILITY, BedPolicy, list_consistent, load_knowledge
from ddxkb.policies.episode import Policy
from ddxkb.protocol import BUDGETS, CURVE, P2_RECORDED, TAU, P1Config, P2Config, p2_fixed

LIST_CONSISTENT = "B-BED-official-list_consistent"
BED_OFFICIAL_DEFINITIONS = {
    "B-BED": "the main B-BED run of baselines.json (BED's stats file, answers from BED's own simulator)",
    "official": (
        "B-BED with the protocol's answers instead of BED's simulator: a binary evidence and a non-default"
        " value are answered as BED's simulator answers them, nothing is filled in from the true disease, and a"
        " categorical or multi-choice 'no' (not recorded, or recorded with its default value) has the likelihood of"
        " the named rule: literal = BED's negative formula; default_value = the share of the default option for"
        " diseases that know the evidence and 1 for the others; uninformative = 1 for every disease;"
        " list_consistent = the likelihood of default_value, read by the utilities too"
    ),
    "stop_swap": (
        "B-BED stopped when the top posterior reaches 0.99 (no utility condition), and P2-value and"
        " P2-recorded stopped when no unasked evidence has an EIG of 0.01 nats or more (no posterior condition), BED's"
        " own stop; question choice is unchanged, so the P2 stops are derived from their trajectories"
    ),
    "comparisons": "each the first run minus the second on the same patients, as in answer_rule.json",
}


def bed_official_suite(ctx: Context, value: P2Config) -> tuple[dict[str, Any], Scored]:
    """The runs and paired comparisons of the BED analyses, and the B-BED run for the reproduction check."""
    kb, counts = ctx.kb, ctx.counts()
    ctx.record_input(BED_STATS)
    knowledge = load_knowledge(kb, ctx.root)
    summaries: dict[str, dict[str, Any]] = {}
    runs: dict[str, Scored] = {}

    def keep(name: str, scored: Scored, extra: dict[str, Any]) -> Scored:
        summaries[name] = {**extra, **report(scored, points=BUDGETS)}
        runs[name] = scored.restricted(BUDGETS)
        return scored

    bed = BedPolicy(knowledge, budgets=CURVE)
    main = keep("B-BED", ctx.score("bed official B-BED", bed, CURVE), protocol_of(bed))
    for rule in OFFICIAL_NEGATIVES:
        policy = dataclasses.replace(bed, negative_rule=rule)
        keep(f"B-BED-official-{rule}", ctx.score(f"bed official {rule}", policy, CURVE), {"negative_rule": rule})
    policy = BedPolicy(list_consistent(knowledge), budgets=CURVE, negative_rule="default_value")
    keep(
        LIST_CONSISTENT, ctx.score("bed official list_consistent", policy, CURVE), {"negative_rule": "list_consistent"}
    )
    policy = dataclasses.replace(bed, tau=TAU, utility_stop=False)
    keep("B-BED-stop-tau", ctx.score("bed stop tau", policy, CURVE), {"tau": TAU, "utility_stop": False})
    for cfg in (value, p2_fixed(P2_RECORDED)):
        scored = ctx.score(f"bed official {cfg.name}", cfg.policy(kb, counts), CURVE)
        keep(cfg.name, scored, {"config": cfg.as_dict()})
        swapped = scored.with_stop(math.inf, STOP_UTILITY)
        keep(f"{cfg.name}-stop-utility", swapped, {"config": cfg.as_dict(), "tau": None, "min_gain": STOP_UTILITY})
    official = [*(f"B-BED-official-{rule}" for rule in OFFICIAL_NEGATIVES), LIST_CONSISTENT]
    pairs = [
        *((name, "B-BED") for name in official),
        *((name, "P2-value") for name in official),
        ("B-BED-stop-tau", "B-BED"),
        ("B-BED-stop-tau", "P2-value"),
        ("B-BED-stop-tau", P2_RECORDED.name),
        ("B-BED", "P2-value-stop-utility"),
        ("B-BED", f"{P2_RECORDED.name}-stop-utility"),
        (LIST_CONSISTENT, "P2-value-stop-utility"),
    ]
    comparisons = {
        rung_name(pair): ladder_rung(pair, runs, BUDGETS, {}, None, BED_OFFICIAL_DEFINITIONS["comparisons"])
        for pair in pairs
    }
    entries = {
        "budgets": list(BUDGETS),
        "definitions": BED_OFFICIAL_DEFINITIONS,
        **summaries,
        "comparisons": comparisons,
    }
    return entries, main


OFF_LIST_SEED = 20261224
OFF_LIST_COUNTS = (1, 3)
OFF_LIST_EPS = 1e-2
WIDE_EPS = "P1-eps-1e-2"
OFF_LIST_MAIN = ("P1", "P2-binary", "P2-value")
OFF_LIST_DEFINITIONS = {
    "added": (
        "k binary evidences outside the list of the true disease, drawn uniformly without replacement and"
        f" recorded as present; numpy default_rng([{OFF_LIST_SEED}, row]) per patient, the k = 1 evidence being the"
        " first of the k = 3 ones"
    ),
    "asked": (
        "the patients asked about an added evidence before the stop: the same with and without the added evidences,"
        " as the episodes are equal until its answer"
    ),
    "asked_by_both": "the patients P1 and P1 with eps 0.01 both ask about an added evidence",
}


def off_list_codes(kb: KB, patient: Patient) -> tuple[str, ...]:
    """The max(OFF_LIST_COUNTS) evidences added to this patient, in drawing order."""
    listed = kb.membership[kb.disease_index[patient.pathology]]
    pool = [e.code for j, e in enumerate(kb.evidences) if e.is_binary and not listed[j]]
    rng = np.random.default_rng([OFF_LIST_SEED, patient.row])
    return tuple(pool[i] for i in rng.permutation(len(pool))[: max(OFF_LIST_COUNTS)])


def with_added(patient: Patient, codes: Sequence[str]) -> Patient:
    return dataclasses.replace(patient, evidences=(*patient.evidences, *((c, None) for c in codes)))


def _asked(s: Scored, added: Sequence[Sequence[str]]) -> BoolArray:
    asked = (not set(codes).isdisjoint(q[: il - 1]) for q, il, codes in zip(s.questions, s.il, added, strict=True))
    return np.fromiter(asked, dtype=np.bool_, count=s.n)


def _stop(s: Scored, mask: BoolArray | None = None) -> dict[str, Any] | None:
    """The stop summary over the patients of `mask`, None when there are none."""
    kept = s if mask is None else s.select([int(r) for r in s.rows[mask]])
    return {"n": kept.n, **report(kept)["stop"]} if kept.n else None


def off_list_suite(ctx: Context, p1: P1Config, p2: Sequence[P2Config]) -> tuple[dict[str, Any], Mapping[str, Scored]]:
    """The entries of off_list.json and the runs on the unchanged records."""
    kb = ctx.kb
    by_name = {cfg.name: cfg for cfg in p2}
    policies: dict[str, Policy] = {
        "P1": p1.policy(kb),
        WIDE_EPS: dataclasses.replace(p1, eps=OFF_LIST_EPS).policy(kb),
        **{name: by_name[name].policy(kb, ctx.counts()) for name in OFF_LIST_MAIN[1:]},
    }
    drawn = [off_list_codes(kb, p) for p in ctx.patients]
    clean = {name: ctx.score(f"off_list {name} k=0", policy, CURVE) for name, policy in policies.items()}
    entries: dict[str, Any] = {name: {"0": _stop(s)} for name, s in clean.items()}
    both: dict[str, Any] = {}
    for k in OFF_LIST_COUNTS:
        added = [codes[:k] for codes in drawn]
        changed = dataclasses.replace(
            ctx, patients=[with_added(p, c) for p, c in zip(ctx.patients, added, strict=True)]
        )
        runs = {name: changed.score(f"off_list {name} k={k}", policy, CURVE) for name, policy in policies.items()}
        asked = {name: _asked(s, added) for name, s in runs.items()}
        for name, s in runs.items():
            before, mask = clean[name], asked[name]
            if not np.array_equal(mask, _asked(before, added)):
                raise RuntimeError(f"{name}, k={k}: the added evidences changed who is asked about them")
            same = s.column("gtpa1") == before.column("gtpa1")
            if not (same & (s.il == before.il))[~mask].all():
                raise RuntimeError(f"{name}, k={k}: a patient not asked about an added evidence changed")
            entries[name][str(k)] = {
                "all": _stop(s),
                "difference": compare(s.restricted(()), before.restricted(()))["stop"],
                "asked": {"n": int(mask.sum()), "share": float(mask.mean())},
                "asked_before": _stop(before, mask),
                "asked_after": _stop(s, mask),
            }
        mask = asked["P1"] & asked[WIDE_EPS]
        both[str(k)] = {
            "n": int(mask.sum()),
            **{
                name: {"before": _stop(clean[name], mask), "after": _stop(runs[name], mask)}
                for name in ("P1", WIDE_EPS)
            },
        }
    return {"definitions": OFF_LIST_DEFINITIONS, **entries, "asked_by_both": both}, clean
