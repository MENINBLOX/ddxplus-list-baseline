"""The exploratory analyses: added off-list evidences and BED's list-consistent statistics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ddxkb import run_posthoc
from ddxkb.data import CONDITIONS_JSON, REPO_ROOT, load_kb
from ddxkb.kb import KB
from ddxkb.policies.bed import BED_STATS, list_consistent, load_knowledge
from ddxkb.posthoc import OFF_LIST_COUNTS, off_list_codes, with_added
from ddxkb.run_eval import GateError
from ddxkb.simulator import positive_codes
from helpers import toy_patient

needs_data = pytest.mark.skipif(
    not (REPO_ROOT / CONDITIONS_JSON).exists() or not (REPO_ROOT / BED_STATS).exists(),
    reason="needs the DDXPlus release",
)


def test_added_evidences_are_binary_off_the_list_and_fixed_per_patient(toy_kb: KB) -> None:
    patient = toy_patient(["fievre", "trav1_@_N"], "fievre", "Alpha")
    codes = off_list_codes(toy_kb, patient)
    listed = toy_kb.membership[toy_kb.disease_index["Alpha"]]
    assert codes == off_list_codes(toy_kb, patient) and len(set(codes)) == len(codes) <= max(OFF_LIST_COUNTS)
    assert codes
    for code in codes:
        assert toy_kb.evidence(code).is_binary and not listed[toy_kb.evidence_index[code]]
    assert positive_codes(toy_kb, with_added(patient, codes)) == positive_codes(toy_kb, patient) | set(codes)


@needs_data
def test_list_consistent_answers_the_default_off_the_list() -> None:
    kb = load_kb()
    k = load_knowledge(kb)
    c = list_consistent(k)
    np.testing.assert_array_equal(c.binary, k.binary)
    for j, ev in enumerate(kb.evidences):
        if ev.is_binary:
            continue
        off, default = ~k.known[:, j], k.option_of(j, ev.default)
        assert c.known[:, j].all() and (c.option_probs[j][off, default] == 1).all()
        assert (c.option_probs[j][off].sum(axis=1) == 1).all()
        np.testing.assert_array_equal(c.option_probs[j][~off], k.option_probs[j][~off])


def test_the_test_split_run_is_gated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DDXKB_UNSEAL", raising=False)
    with pytest.raises(SystemExit, match="DDXKB_UNSEAL=1 is not set"):
        run_posthoc.main(["--root", str(tmp_path)])
    with pytest.raises(GateError, match="results of the paper"):
        run_posthoc.run({}, tmp_path, tmp_path / "results/test", 1)
    with pytest.raises(GateError, match="run it first"):
        run_posthoc.run({}, tmp_path, tmp_path / "outputs/test", 1)
    (tmp_path / "outputs/test").mkdir(parents=True)
    for name in ("main.json", "off_list.json"):
        (tmp_path / "outputs/test" / name).write_text("{}")
    with pytest.raises(GateError, match="results exist"):
        run_posthoc.run({}, tmp_path, tmp_path / "outputs/test", 1)
