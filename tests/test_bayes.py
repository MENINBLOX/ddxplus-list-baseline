from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import random

import numpy as np
import pytest

from ddxkb.data import Patient, read_release_json
from ddxkb.evaluation import Scored, ScoreTask
from ddxkb.frequencies import N_AGE_BINS
from ddxkb.kb import KB, BoolArray, FloatArray
from ddxkb.policies.bayes import (
    BayesPolicy,
    LikelihoodTable,
    Prior,
    QuestionChoice,
    best_open_gain,
    expected_information_gain,
    frequency_prior,
    frequency_table,
    membership_table,
    select_question,
    uniform_prior,
)
from ddxkb.protocol import MIN_GAIN
from ddxkb.runner import chunks, map_items, worker_pool
from ddxkb.simulator import Answer, AnswerMode, Hierarchy, Oracle, Start, StartInput
from helpers import binary_kb, toy_counts, toy_patient

# The budgets and cap of the independent implementation the tests compare with: |T| <= 30, the initial evidence
# included.
FIRST_CAP = 30
BUDGETS = (0, 5, 10, 15, 20, 29)


def _h(*p: float) -> float:
    return -sum(x * math.log(x) for x in p)


# e1 splits {A, B} from {C, D}; e2 and e3 single out A and B; e0 and e4 are on every list.
QUAD = {"A": ["e0", "e1", "e2", "e4"], "B": ["e0", "e1", "e3", "e4"], "C": ["e0", "e4"], "D": ["e0", "e4"]}
QUAD_ORDER = ["e0", "e1", "e2", "e3", "e4"]


@pytest.fixture
def quad() -> KB:
    return binary_kb(QUAD, QUAD_ORDER)


def _patient_a() -> Patient:
    return toy_patient(["e0", "e1", "e2", "e4"], initial="e0", pathology="A")


def _policy(
    kb: KB, tau: float | None, budgets: tuple[int, ...] = (), max_il: int = 5, min_gain: float | None = None
) -> BayesPolicy:
    return BayesPolicy(membership_table(kb, 0.8, 0.2), uniform_prior(kb), tau, budgets, max_il, min_gain=min_gain)


def _naive_eig(q: FloatArray, outcome_probs: FloatArray) -> float:
    """H(D) - sum_y P(y) H(D | y) for one component given (diseases x outcomes) probabilities."""
    h_d = _h(*q)
    expected = 0.0
    for y in range(outcome_probs.shape[1]):
        joint = q * outcome_probs[:, y]
        p_y = joint.sum()
        expected += p_y * _h(*(joint / p_y))
    return h_d - expected


def test_membership_table_is_alpha_inside_eps_outside(quad: KB) -> None:
    t = membership_table(quad, 0.8, 0.2)
    assert t.mode is AnswerMode.BINARY
    assert t.probs.shape == (4, 10)
    assert t.probs[:, 2].tolist() == [0.8, 0.8, 0.2, 0.2]
    assert t.probs[:, 3] == pytest.approx([0.2, 0.2, 0.8, 0.8])
    assert t.outcome_columns(Answer("e1", positive=True)) == [2]
    assert t.outcome_columns(Answer("e1", positive=False)) == [3]
    with pytest.raises(ValueError):
        membership_table(quad, 1.0, 0.2)


def test_eig_matches_the_closed_form(quad: KB) -> None:
    gain = expected_information_gain(membership_table(quad, 0.8, 0.2), np.full(4, 0.25))
    h80 = _h(0.8, 0.2)
    expected = [0.0, _h(0.5, 0.5) - h80, _h(0.35, 0.65) - h80, _h(0.35, 0.65) - h80, 0.0]
    assert gain == pytest.approx(expected, abs=1e-12)


def test_eig_matches_the_definition_for_any_posterior(quad: KB) -> None:
    t = membership_table(quad, 0.7, 0.05)
    q = np.array([0.5, 0.3, 0.15, 0.05])
    gain = expected_information_gain(t, q)
    for j in range(quad.n_evidences):
        assert gain[j] == pytest.approx(_naive_eig(q, t.probs[:, 2 * j : 2 * j + 2]), abs=1e-12)


def test_selection_skips_asked_and_breaks_ties_by_kb_order() -> None:
    gain = np.array([0.1, 0.3, 0.3 + 1e-14, 0.2])
    assert select_question(gain, np.array([False, False, False, False])) == 1
    assert select_question(gain, np.array([False, True, False, False])) == 2
    with pytest.raises(RuntimeError):
        select_question(gain, np.ones(4, dtype=bool))


def test_hand_computed_episode(quad: KB) -> None:
    ep = _policy(quad, tau=0.9).run(_patient_a())
    # e1 splits the four diseases in half; then e2 and e3 tie and e2 comes first in the file; e4 is
    # uninformative and left for last. tau = 0.9 is never reached, so |T| hits max_il = 5.
    assert ep.questions == ("e1", "e2", "e3", "e4")
    assert ep.il == 5
    assert ep.asked == ep.questions
    assert ep.posterior == pytest.approx([16 / 19, 1 / 19, 1 / 19, 1 / 19])
    assert ep.gold == 0


def test_kb_order_decides_a_tied_question() -> None:
    kb = binary_kb(QUAD, ["e0", "e1", "e3", "e2", "e4"])
    ep = _policy(kb, tau=0.9).run(_patient_a())
    assert ep.questions[:2] == ("e1", "e3")


def test_stops_once_the_posterior_reaches_tau(quad: KB) -> None:
    ep = _policy(quad, tau=0.8).run(_patient_a())
    assert (ep.il, ep.questions) == (4, ("e1", "e2", "e3"))
    assert ep.posterior.max() == pytest.approx(16 / 19)


def test_budget_curve_bookkeeping(quad: KB) -> None:
    ep = _policy(quad, tau=0.8, budgets=(0, 1, 2, 3, 4)).run(_patient_a())
    # Budgets run past the stop on the same trajectory; the stopped result is unchanged.
    assert (ep.il, ep.questions) == (4, ("e1", "e2", "e3", "e4"))
    assert ep.asked == ("e1", "e2", "e3")
    expected = [
        [0.25, 0.25, 0.25, 0.25],
        [0.4, 0.4, 0.1, 0.1],
        [8 / 11, 2 / 11, 1 / 22, 1 / 22],
        [16 / 19, 1 / 19, 1 / 19, 1 / 19],
        [16 / 19, 1 / 19, 1 / 19, 1 / 19],
    ]
    assert ep.budget_posteriors == pytest.approx(np.array(expected))
    assert np.array_equal(ep.at_budget(3), ep.posterior)
    no_stop = _policy(quad, tau=None, budgets=(2,)).run(_patient_a())
    assert np.array_equal(no_stop.at_budget(2), ep.at_budget(2))
    assert no_stop.il == 5


def test_budget_tau_and_min_gain_validation(quad: KB) -> None:
    with pytest.raises(ValueError):
        _policy(quad, tau=0.9, budgets=(5,), max_il=5)
    with pytest.raises(ValueError):
        _policy(quad, tau=0.9, budgets=(2, 1))
    with pytest.raises(ValueError):
        _policy(quad, tau=0.0)
    with pytest.raises(ValueError, match="min_gain"):
        _policy(quad, tau=0.9, min_gain=0.0)


def test_stops_once_no_unasked_question_has_gain(quad: KB) -> None:
    # After e1, e2 and e3 only e4 is left, on every list and so worth nothing: the episode stops at |T| = 4
    # below tau, where without the gain rule it asks e4 and stops at max_il.
    ep = _policy(quad, tau=0.9, min_gain=1e-6).run(_patient_a())
    assert (ep.il, ep.questions) == (4, ("e1", "e2", "e3"))
    assert ep.posterior == pytest.approx([16 / 19, 1 / 19, 1 / 19, 1 / 19])
    assert _policy(quad, tau=0.9).run(_patient_a()).il == 5
    # A large min_gain stops before the first question: e1 is worth ln 2 - H(0.8) = 0.193 nats.
    assert _policy(quad, tau=0.9, min_gain=0.2).run(_patient_a()).il == 1
    assert _policy(quad, tau=0.9, min_gain=0.19).run(_patient_a()).il > 1


def test_budget_gains_are_the_best_unasked_eig(quad: KB) -> None:
    table = membership_table(quad, 0.8, 0.2)
    ep = _policy(quad, tau=None, budgets=(0, 1, 2, 3, 4)).run(_patient_a())
    asked = [0]
    for k, q in enumerate(ep.budget_posteriors):
        open_gains = [_naive_eig(q, table.probs[:, 2 * j : 2 * j + 2]) for j in range(5) if j not in asked]
        expected = max(max(open_gains), 0.0) if open_gains else 0.0
        assert ep.budget_gains[k] == pytest.approx(expected, abs=1e-12)
        if k < len(ep.questions):
            asked.append(QUAD_ORDER.index(ep.questions[k]))
    assert ep.budget_gains[0] == pytest.approx(_h(0.5, 0.5) - _h(0.8, 0.2))
    assert ep.budget_gains[3] < 1e-12 and ep.budget_gains[4] == 0.0


def test_best_open_gain() -> None:
    gain = np.array([0.5, 0.2, -1e-17])
    assert best_open_gain(gain, np.array([True, False, False])) == 0.2
    assert best_open_gain(gain, np.array([True, True, False])) == 0.0
    assert best_open_gain(gain, np.ones(3, dtype=bool)) == 0.0


@dataclasses.dataclass(frozen=True)
class _Scripted:
    """Asks evidence indices in the given order and records the state it is shown."""

    order: tuple[int, ...]
    seen: list[tuple[list[bool], list[bool]]] = dataclasses.field(default_factory=list, compare=False)

    def start(self, table: LikelihoodTable, patient: Patient) -> QuestionChoice:
        it = iter(self.order)

        def choose(posterior: FloatArray, asked: BoolArray, positive: BoolArray, gain: FloatArray) -> int:
            assert not asked.flags.writeable and not positive.flags.writeable
            assert np.array_equal(gain, expected_information_gain(table, posterior))
            self.seen.append((asked.tolist(), positive.tolist()))
            return next(it)

        return choose


def test_a_selector_sees_the_asked_and_positive_masks(quad: KB) -> None:
    script = _Scripted((3, 1))
    pol = BayesPolicy(membership_table(quad, 0.8, 0.2), uniform_prior(quad), None, (), 3, script)
    ep = pol.run(_patient_a())
    assert ep.questions == ("e3", "e1")
    # Patient A has e0, e1, e2 and e4; e3 is answered no.
    assert script.seen == [
        ([True, False, False, False, False], [True, False, False, False, False]),
        ([True, False, False, True, False], [True, False, False, False, False]),
    ]


def test_a_selector_cannot_repeat_a_question(quad: KB) -> None:
    pol = BayesPolicy(membership_table(quad, 0.8, 0.2), uniform_prior(quad), None, (), 3, _Scripted((2, 2)))
    with pytest.raises(ValueError, match="already asked"):
        pol.run(_patient_a())


def test_implied_answers_enter_the_posterior_without_a_turn(toy_kb: KB) -> None:
    table = membership_table(toy_kb, 0.5, 1e-3)
    script = _Scripted((2, 0, 1))
    pol = BayesPolicy(table, uniform_prior(toy_kb), None, (0, 1), 6, script, hierarchy=Hierarchy.IMPLICIT)
    # Three of the seven evidences are linked, so the cap leaves room for them all to close without a turn.
    assert pol.length_cap == 7 - 3
    alpha = toy_patient(["toux", "fievre"], initial="toux", pathology="Alpha")
    with pytest.raises(ValueError, match="already asked"):
        pol.run(alpha)
    # douleur (no) implies douleur_intens and douleur_lieu (no): one question, three answers.
    no = [Answer(c, False) for c in ("douleur", "douleur_intens", "douleur_lieu")]
    log_post = np.log(np.full(3, 1 / 3)) + table.log_likelihood(Answer("toux", True))
    expected = log_post + sum(table.log_likelihood(a) for a in no)
    assert script.seen[1][0] == [False, True, True, True, True, False, False]
    run = BayesPolicy(table, uniform_prior(toy_kb), None, (0, 1), 2, _Scripted((2,)), hierarchy=Hierarchy.IMPLICIT)
    ep = run.run(alpha)
    assert (ep.questions, ep.il) == (("douleur",), 2)
    assert ep.at_budget(1) == pytest.approx(np.exp(expected) / np.exp(expected).sum())


def test_parent_first_keeps_children_closed_until_the_parent_is_positive(toy_kb: KB) -> None:
    table = membership_table(toy_kb, 0.5, 1e-3)
    beta = toy_patient(["douleur", "douleur_lieu_@_dos", "atcd"], initial="atcd")
    blocked = BayesPolicy(table, uniform_prior(toy_kb), None, (), 3, _Scripted((4,)), hierarchy=Hierarchy.PARENT_FIRST)
    with pytest.raises(ValueError, match="before its parent douleur"):
        blocked.run(beta)
    script = _Scripted((2, 4))
    pol = BayesPolicy(table, uniform_prior(toy_kb), None, (), 3, script, hierarchy=Hierarchy.PARENT_FIRST)
    assert pol.run(beta).questions == ("douleur", "douleur_lieu")
    # Before douleur is known positive both of its children are closed; after it, they open.
    assert script.seen[0][0] == [False, False, False, True, True, False, True]
    assert script.seen[1][0] == [False, False, True, False, False, False, True]
    greedy = BayesPolicy(table, uniform_prior(toy_kb), None, (), 4, hierarchy=Hierarchy.PARENT_FIRST)
    # Alpha has no pain, so its subquestions never open.
    alpha = toy_patient(["fievre", "toux"], initial="fievre", pathology="Alpha")
    assert not {"douleur_intens", "douleur_lieu"} & set(greedy.run(alpha).questions)


def test_same_output_twice(toy_kb: KB) -> None:
    pol = BayesPolicy(membership_table(toy_kb, 0.5, 1e-3), uniform_prior(toy_kb), 0.99, (0, 1, 3))
    p = toy_patient(["douleur", "douleur_intens_@_2", "douleur_lieu_@_dos", "atcd", "trav1_@_N"], initial="douleur")
    a, b = pol.run(p), pol.run(p)
    assert a.questions == b.questions and a.il == b.il
    assert np.array_equal(a.posterior, b.posterior)
    assert np.array_equal(a.budget_posteriors, b.budget_posteriors)


def test_frequency_table_binary_mode(toy_kb: KB) -> None:
    t = frequency_table(toy_kb, toy_counts(), 1.0, AnswerMode.BINARY)
    assert t.probs.shape == (3, 14)
    assert t.probs[:, 0] == pytest.approx([10 / 12, 1 / 10, 3 / 4])
    # douleur_lieu in binary mode: any non-default location.
    assert t.probs[:, 8] == pytest.approx([1 / 12, 7 / 10, 3 / 4])


def test_frequency_table_value_mode(toy_kb: KB) -> None:
    t = frequency_table(toy_kb, toy_counts(), 1.0, AnswerMode.VALUE)
    # Components: 3 binaries, intens (4 values), lieu (3 options), trav1 (3 values), atcd.
    assert t.evidence_start.tolist() == [0, 1, 2, 3, 4, 7, 8]
    intens = t.probs[:, t.component_start[3] : t.component_start[3] + 4]
    # Beta: 8 rows, values 1/2/3 held by 1/3/4, so the default 0 by none; lam = 1 over 4 values.
    assert intens[1] == pytest.approx([1 / 12, 2 / 12, 4 / 12, 5 / 12])
    assert intens[0] == pytest.approx([11 / 14, 1 / 14, 1 / 14, 1 / 14])
    tete = t.probs[:, t.component_start[4] : t.component_start[4] + 2]
    assert tete[1] == pytest.approx([5 / 10, 5 / 10])
    assert tete[2] == pytest.approx([3 / 4, 1 / 4])


def test_value_answers_pick_one_column_per_component(toy_kb: KB) -> None:
    t = frequency_table(toy_kb, toy_counts(), 1.0, AnswerMode.VALUE)
    lieu = int(t.evidence_start[4])
    s = [int(t.component_start[lieu + i]) for i in range(3)]
    assert t.outcome_columns(Answer("douleur_lieu", True, ("tete", "ventre"))) == [s[0], s[1] + 1, s[2]]
    assert t.outcome_columns(Answer("douleur_lieu", False)) == [s[0] + 1, s[1] + 1, s[2] + 1]
    intens = int(t.component_start[3])
    assert t.outcome_columns(Answer("douleur_intens", True, ("2",))) == [intens + 2]
    assert t.outcome_columns(Answer("douleur_intens", False)) == [intens]
    ll = t.log_likelihood(Answer("douleur_lieu", True, ("tete", "ventre")))
    assert ll == pytest.approx(np.log(t.probs[:, s[0]] * t.probs[:, s[1] + 1] * t.probs[:, s[2]]))
    with pytest.raises(ValueError, match="categorical"):
        t.outcome_columns(Answer("douleur_intens", True, ("1", "2")))


def test_value_mode_eig(toy_kb: KB) -> None:
    t = frequency_table(toy_kb, toy_counts(), 1.0, AnswerMode.VALUE)
    q = np.array([0.2, 0.5, 0.3])
    gain = expected_information_gain(t, q)
    c = int(t.component_start[3])
    assert gain[3] == pytest.approx(_naive_eig(q, t.probs[:, c : c + 4]), abs=1e-12)
    first = int(t.evidence_start[4])
    options = [_naive_eig(q, t.probs[:, t.component_start[first + i] :][:, :2]) for i in range(3)]
    assert gain[4] == pytest.approx(max(options), abs=1e-12)


def _component(t: LikelihoodTable, code: str, k: int = 0) -> FloatArray:
    """The outcome columns of component `k` of an evidence."""
    c = int(t.evidence_start[t.kb.evidence_index[code]]) + k
    end = int(t.component_start[c + 1]) if c + 1 < len(t.component_start) else t.probs.shape[1]
    return np.asarray(t.probs[:, int(t.component_start[c]) : end])


def test_frequency_table_recorded_mode(toy_kb: KB) -> None:
    """The recorded mode on the toy counts with lam = 1: rows Alpha 10, Beta 8, Gamma 2."""
    t = frequency_table(toy_kb, toy_counts(), 1.0, AnswerMode.RECORDED)
    value = frequency_table(toy_kb, toy_counts(), 1.0, AnswerMode.VALUE)
    assert t.mode is AnswerMode.RECORDED
    # Components: 3 binaries, intens (not recorded + 4 values), lieu (recorded + 3 options), trav1 (not recorded +
    # 3 values), atcd.
    assert t.evidence_start.tolist() == [0, 1, 2, 3, 4, 8, 9]
    assert t.component_start.tolist() == [0, 2, 4, 6, 11, 13, 15, 17, 19, 23]
    assert t.probs.shape == (3, 25)
    assert np.add.reduceat(t.probs, t.component_start, axis=1) == pytest.approx(np.ones((3, 10)), abs=1e-12)
    # douleur_intens, [not recorded, 0, 1, 2, 3] over n + 5: no record of Alpha holds it; all 8 of Beta do, with
    # values 1/2/3 by 1/3/4 and so the default by none; both of Gamma's hold value 2.
    intens = _component(t, "douleur_intens")
    assert intens[0] == pytest.approx([11 / 15, 1 / 15, 1 / 15, 1 / 15, 1 / 15])
    assert intens[1] == pytest.approx([1 / 13, 1 / 13, 2 / 13, 4 / 13, 5 / 13])
    assert intens[2] == pytest.approx([1 / 7, 1 / 7, 1 / 7, 3 / 7, 1 / 7])
    # trav1, [not recorded, N, AfriqN, Asie] over n + 4: Alpha's 10 records hold it, 9 with the default and 1 with
    # Asie; 5 of Beta's 8 and 1 of Gamma's 2 hold it, all with the default.
    trav1 = _component(t, "trav1")
    assert trav1[0] == pytest.approx([1 / 14, 10 / 14, 1 / 14, 2 / 14])
    assert trav1[1] == pytest.approx([4 / 12, 6 / 12, 1 / 12, 1 / 12])
    assert trav1[2] == pytest.approx([2 / 6, 2 / 6, 1 / 6, 1 / 6])
    # douleur_lieu: [recorded, not recorded] over n + 2 (recorded by 0, 7 and 2 records), then the options as in
    # value mode.
    assert _component(t, "douleur_lieu")[:, 0] == pytest.approx([1 / 12, 8 / 10, 3 / 4])
    assert _component(t, "douleur_lieu").shape == (3, 2)
    for option in range(3):
        assert np.array_equal(_component(t, "douleur_lieu", 1 + option), _component(value, "douleur_lieu", option))
    for code in ("fievre", "toux", "douleur", "atcd"):
        assert np.array_equal(_component(t, code), _component(value, code))


def test_recorded_answers_pick_their_outcome_columns(toy_kb: KB) -> None:
    t = frequency_table(toy_kb, toy_counts(), 1.0, AnswerMode.RECORDED)
    intens = int(t.component_start[t.evidence_start[3]])
    # Categorical: not recorded, recorded with the default, recorded with a value.
    assert t.outcome_columns(Answer("douleur_intens", False, recorded=False)) == [intens]
    assert t.outcome_columns(Answer("douleur_intens", False, recorded=True)) == [intens + 1]
    assert t.outcome_columns(Answer("douleur_intens", True, ("2",), recorded=True)) == [intens + 3]
    trav1 = int(t.component_start[t.evidence_start[5]])
    assert t.outcome_columns(Answer("trav1", False, recorded=False)) == [trav1]
    assert t.outcome_columns(Answer("trav1", False, recorded=True)) == [trav1 + 1]
    assert t.outcome_columns(Answer("trav1", True, ("Asie",), recorded=True)) == [trav1 + 3]
    # Multi-choice: the recorded component, then one column per option.
    lieu = int(t.evidence_start[4])
    s = [int(t.component_start[lieu + i]) for i in range(4)]
    chosen = Answer("douleur_lieu", True, ("tete", "ventre"), recorded=True)
    assert t.outcome_columns(chosen) == [s[0], s[1], s[2] + 1, s[3]]
    assert t.outcome_columns(Answer("douleur_lieu", False, recorded=True)) == [s[0], s[1] + 1, s[2] + 1, s[3] + 1]
    assert t.outcome_columns(Answer("douleur_lieu", False, recorded=False)) == [s[0] + 1, s[1] + 1, s[2] + 1, s[3] + 1]
    assert t.log_likelihood(chosen) == pytest.approx(
        np.log(t.probs[:, s[0]] * t.probs[:, s[1]] * t.probs[:, s[2] + 1] * t.probs[:, s[3]])
    )
    # Binary evidences are answered and read as in the other modes.
    fievre = int(t.component_start[t.evidence_start[0]])
    assert t.outcome_columns(Answer("fievre", True)) == [fievre]
    assert t.outcome_columns(Answer("fievre", False)) == [fievre + 1]
    # An answer of another rule does not say whether the evidence is recorded, and this table needs it.
    for code in ("douleur_intens", "douleur_lieu", "trav1"):
        with pytest.raises(ValueError, match="does not say whether the record holds it"):
            t.outcome_columns(Answer(code, False))
    with pytest.raises(ValueError, match="positive and not recorded"):
        t.outcome_columns(Answer("trav1", True, ("Asie",), recorded=False))
    with pytest.raises(ValueError, match="categorical"):
        t.outcome_columns(Answer("douleur_intens", True, ("1", "2"), recorded=True))


def test_recorded_mode_eig(toy_kb: KB) -> None:
    t = frequency_table(toy_kb, toy_counts(), 1.0, AnswerMode.RECORDED)
    q = np.array([0.2, 0.5, 0.3])
    gain = expected_information_gain(t, q)
    assert gain[3] == pytest.approx(_naive_eig(q, _component(t, "douleur_intens")), abs=1e-12)
    assert gain[5] == pytest.approx(_naive_eig(q, _component(t, "trav1")), abs=1e-12)
    components = [_naive_eig(q, _component(t, "douleur_lieu", k)) for k in range(4)]
    assert gain[4] == pytest.approx(max(components), abs=1e-12)
    # Whether trav1 is recorded tells the diseases apart where its values alone do not.
    value = expected_information_gain(frequency_table(toy_kb, toy_counts(), 1.0, AnswerMode.VALUE), q)
    assert gain[5] > value[5] + 0.01


def _table_sha256(t: LikelihoodTable) -> str:
    h = hashlib.sha256()
    for a in (t.probs, t.component_start.astype(np.int64), t.evidence_start.astype(np.int64)):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


# The tables of the four main P2 variants on the toy counts, byte for byte.
MAIN_TABLES = {
    (AnswerMode.BINARY, 1.0): "6b2e05a2b9d0ce2877b16e8aff3ecb88f6a147eab6ac735d04b669b3c477cce6",
    (AnswerMode.BINARY, 0.5): "7121d204177324386de067ced6c42d75df8dc9ca039de068fb5b18d714194152",
    (AnswerMode.VALUE, 1.0): "80be6e05bd14554cb649f711dcb441b82832ea0d836878cbd2f430831a1bcb37",
    (AnswerMode.VALUE, 0.5): "8a39aa8abb69dba2823f97cbe9dab5d3d4555351209e8053037f679c51282229",
}


def test_binary_and_value_tables_never_read_the_recorded_counts(toy_kb: KB) -> None:
    """The tables of the main variants are fixed bytes, whatever the recorded counts hold."""
    counts = toy_counts()
    other = dataclasses.replace(counts, recorded=np.maximum(counts.positive, counts.rows[:, None] - 1))
    assert not np.array_equal(other.recorded, counts.recorded)
    for (mode, lam), digest in MAIN_TABLES.items():
        assert _table_sha256(frequency_table(toy_kb, counts, lam, mode)) == digest, (mode, lam)
        assert _table_sha256(frequency_table(toy_kb, other, lam, mode)) == digest, (mode, lam)
    recorded = frequency_table(toy_kb, counts, 1.0, AnswerMode.RECORDED)
    assert _table_sha256(frequency_table(toy_kb, other, 1.0, AnswerMode.RECORDED)) != _table_sha256(recorded)


def test_only_a_recorded_policy_is_told_whether_an_evidence_is_recorded(
    toy_kb: KB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two records that differ only in a recorded default value are one patient to a policy of the
    protocol's answer rules, and two to the recorded policy."""
    counts = toy_counts()
    with_default = toy_patient(["douleur", "douleur_intens_@_3", "douleur_lieu_@_dos", "trav1_@_N"], initial="douleur")
    without = dataclasses.replace(with_default, evidences=with_default.evidences[:-1])
    asked_as: list[AnswerMode] = []

    class Spy(Oracle):
        def __init__(self, kb: KB, patient: Patient, mode: AnswerMode = AnswerMode.VALUE) -> None:
            asked_as.append(mode)
            super().__init__(kb, patient, mode)

    monkeypatch.setattr("ddxkb.policies.bayes.Oracle", Spy)
    for mode in AnswerMode:
        # Seven evidences and a cap of seven: every evidence is asked, so the two posteriors hear every answer.
        pol = BayesPolicy(frequency_table(toy_kb, counts, 1.0, mode), frequency_prior(counts, 1.0), None, (6,), 7)
        a, b = pol.run(with_default), pol.run(without)
        assert set(a.questions) == set(b.questions) == {e.code for e in toy_kb.evidences} - {"douleur"}
        assert asked_as[-2:] == [mode, mode]
        if mode is AnswerMode.RECORDED:
            assert not np.allclose(a.posterior, b.posterior)
            answer = Oracle(toy_kb, with_default, mode).answer("trav1")
            other = Oracle(toy_kb, without, mode).answer("trav1")
            ratio = np.exp(pol.table.log_likelihood(answer) - pol.table.log_likelihood(other))
            # trav1 recorded with the default against not recorded: (r - v + 1) / (n - r + 1) per disease.
            assert ratio == pytest.approx([10 / 1, 6 / 4, 2 / 2])
        else:
            assert a.questions == b.questions
            assert np.array_equal(a.posterior, b.posterior)
            assert np.array_equal(a.budget_posteriors, b.budget_posteriors)
    membership = BayesPolicy(membership_table(toy_kb, 0.5, 1e-3), uniform_prior(toy_kb), None, (), 3)
    membership.run(with_default)
    assert asked_as[-1] is AnswerMode.BINARY


def test_every_answer_mode_runs_a_frequency_episode(toy_kb: KB) -> None:
    counts = toy_counts()
    p = toy_patient(["douleur", "douleur_intens_@_3", "douleur_lieu_@_dos", "atcd", "trav1_@_N"], initial="douleur")
    for mode in AnswerMode:
        pol = BayesPolicy(frequency_table(toy_kb, counts, 0.5, mode), frequency_prior(counts, 0.5), None, (), 4)
        ep = pol.run(p)
        assert ep.il == 4 and len(set(ep.questions)) == 3


def test_frequency_prior(toy_kb: KB) -> None:
    counts = toy_counts()
    flat = frequency_prior(counts, 1.0)
    assert np.exp(flat.log_p) == pytest.approx([11 / 23, 9 / 23, 3 / 23])
    by = frequency_prior(counts, 1.0, by_age_sex=True)
    assert by.log_p.shape == (N_AGE_BINS, 2, 3)
    boy = Start(Answer("fievre", True), age=1, sex="M")
    # Ages 1-4, male: only Beta's 2 rows, both aged 1.
    assert np.exp(by(boy)) == pytest.approx([1 / 5, 3 / 5, 1 / 5])
    assert np.array_equal(by(Start(Answer("fievre", True), age=3, sex="M")), by(boy))
    assert np.exp(uniform_prior(toy_kb).log_p) == pytest.approx([1 / 3] * 3)
    assert np.array_equal(flat(boy), flat(Start(Answer("fievre", True))))
    assert (flat.inputs, by.inputs) == (frozenset(), frozenset({StartInput.AGE, StartInput.SEX}))
    with pytest.raises(ValueError, match="age and sex"):
        by(Start(Answer("fievre", True)))
    with pytest.raises(ValueError, match="age groups"):
        Prior(by.log_p[:-1])


def test_a_policy_reads_age_and_sex_only_through_its_prior(toy_kb: KB) -> None:
    counts = toy_counts()
    table = frequency_table(toy_kb, counts, 1.0, AnswerMode.BINARY)
    p = toy_patient(["douleur", "atcd"], initial="douleur")
    by = BayesPolicy(table, frequency_prior(counts, 1.0, by_age_sex=True), None, (0,), 4)
    assert by.start_inputs == set(StartInput)
    expected = by.prior(Start(Answer("douleur", True), 40, "F")) + table.log_likelihood(Answer("douleur", True))
    assert by.run(p).at_budget(0) == pytest.approx(np.exp(expected) / np.exp(expected).sum())
    older = by.run(dataclasses.replace(p, age=80, sex="M")).at_budget(0)
    assert not np.allclose(older, by.run(p).at_budget(0))
    flat = BayesPolicy(table, frequency_prior(counts, 1.0), None, (0,), 4)
    assert flat.start_inputs == {StartInput.INITIAL_EVIDENCE}
    assert np.array_equal(flat.run(p).at_budget(0), flat.run(dataclasses.replace(p, age=80, sex="M")).at_budget(0))


def test_table_rejects_zero_likelihoods(quad: KB) -> None:
    t = membership_table(quad, 0.8, 0.2)
    probs = np.array(t.probs)
    probs[0, 0], probs[0, 1] = 1.0, 0.0
    with pytest.raises(ValueError, match="strictly"):
        LikelihoodTable(quad, AnswerMode.BINARY, probs, np.array(t.component_start), np.array(t.evidence_start))


def _sample(validation: list[Patient]) -> list[Patient]:
    """A 20,000-patient validation sample: random.Random(0).sample of the rows."""
    return [validation[i] for i in random.Random(0).sample(range(len(validation)), 20_000)]


def _p1(kb: KB, validation: list[Patient], min_gain: float | None = MIN_GAIN) -> tuple[float, float, list[float]]:
    """Tie-aware GTPA@1 (%) and mean IL at the stop, and the GTPA@1 curve (%) over BUDGETS, at the first cap."""
    pol = BayesPolicy(
        membership_table(kb, 0.5, 1e-3), uniform_prior(kb), 0.99, BUDGETS, max_il=FIRST_CAP, min_gain=min_gain
    )
    processes = min(16, os.cpu_count() or 1)
    with worker_pool(processes) as pool:
        s = Scored.concat(map_items(ScoreTask(pol, kb, BUDGETS), chunks(_sample(validation), 4 * processes), pool))
    assert s.n == 20_000 and not s.failed.any()
    curve = [100 * float(s.column("gtpa1", b).mean()) for b in BUDGETS]
    return 100 * float(s.column("gtpa1").mean()), float(s.il.mean()), curve


def test_p1_on_a_sample(real_kb: KB, validation: list[Patient]) -> None:
    # Without the gain stop, 8% of these patients reach |T| = 30 below tau, asking questions worth nothing.
    g1, il, curve = _p1(real_kb, validation)
    assert (round(g1, 2), round(il, 2)) == (98.40, 11.65)
    assert [round(x, 2) for x in curve] == [25.47, 64.95, 85.30, 93.46, 96.86, 98.44]
    g1, il, _ = _p1(real_kb, validation, min_gain=None)
    assert (round(g1, 2), round(il, 2)) == (98.40, 12.15)


def test_p1_equals_an_independent_implementation_under_its_tie_order(real_kb: KB, validation: list[Patient]) -> None:
    # An independent implementation gives 98.39% / IL 11.46 on this sample; it breaks EIG ties by code name.
    conditions, evidences = read_release_json()
    by_name = KB.from_json(
        dict(sorted(conditions.items(), key=lambda kv: str(kv[1]["condition_name"]))), dict(sorted(evidences.items()))
    )
    g1, il, curve = _p1(by_name, validation)
    assert (round(g1, 2), round(il, 2)) == (98.39, 11.46)
    assert [round(x, 2) for x in curve] == [25.47, 64.85, 85.39, 93.85, 96.96, 98.42]
