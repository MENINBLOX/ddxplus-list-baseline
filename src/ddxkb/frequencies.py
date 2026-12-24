"""Train frequencies for the frequency-Bayes policy P2, counted from the whole train split
as BED counts them (Casande-RL `Baselines/BED/data_utils.py`).

In `positive` and `value` a record value equal to the evidence's default counts as absent, as the oracle answers;
`recorded` counts the evidence whatever its value.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ddxkb.data import Patient
from ddxkb.kb import KB
from ddxkb.simulator import present_values

IntArray = npt.NDArray[np.int64]

# The eight age groups of the official baselines: [0,1), 1-4, 5-14, 15-29, 30-44, 45-59, 60-74, 75+
# (`encode_age` in DDXPlus `basd/sim_utils.py` and CASANDE `chloe/utils/sim_utils.py`).
AGE_BIN_EDGES = (1, 5, 15, 30, 45, 60, 75)
N_AGE_BINS = len(AGE_BIN_EDGES) + 1
SEXES = ("F", "M")


def age_bin(age: int) -> int:
    """The age group of `age`: group k holds the ages from AGE_BIN_EDGES[k - 1] up to AGE_BIN_EDGES[k] - 1."""
    if age < 0:
        raise ValueError(f"negative age {age}")
    return bisect.bisect_right(AGE_BIN_EDGES, age)


def sex_index(sex: str) -> int:
    if sex not in SEXES:
        raise ValueError(f"unknown sex {sex!r}")
    return SEXES.index(sex)


def value_columns(kb: KB) -> tuple[tuple[int, str], ...]:
    """(evidence index, value) for every non-default value of a categorical or multi-choice evidence, in
    KB evidence order and catalogue value order."""
    return tuple((j, v) for j, e in enumerate(kb.evidences) if not e.is_binary for v in e.values if v != e.default)


@dataclass(frozen=True, eq=False)
class FrequencyCounts:
    """Record counts per disease in KB order.

    `by_age_sex[d, a, s]` counts records of d aged a years with sex SEXES[s], up to the oldest record;
    `age_groups` sums it over the age groups. `positive[d, j]` counts records of d with evidence j present
    (a non-default value for a categorical or multi-choice one); `value[d, c]` counts records of d holding
    `value_columns(kb)[c]`. `recorded[d, j]` counts records of d holding evidence j with any value, its default
    included; for a binary evidence it equals `positive[d, j]`.
    """

    rows: IntArray
    by_age_sex: IntArray
    positive: IntArray
    value: IntArray
    recorded: IntArray

    def __post_init__(self) -> None:
        d = self.rows.shape[0]
        if self.by_age_sex.ndim != 3 or self.by_age_sex.shape[::2] != (d, len(SEXES)):
            raise ValueError(f"by_age_sex has shape {self.by_age_sex.shape}")
        if self.positive.shape[0] != d or self.value.shape[0] != d:
            raise ValueError("count tables disagree on the number of diseases")
        if not np.array_equal(self.by_age_sex.sum(axis=(1, 2)), self.rows):
            raise ValueError("age/sex cells do not add up to the disease rows")
        if self.recorded.shape != self.positive.shape:
            raise ValueError(f"recorded has shape {self.recorded.shape}, positive {self.positive.shape}")
        if ((self.recorded < self.positive) | (self.recorded > self.rows[:, None])).any():
            raise ValueError("recorded counts must lie between the positive counts and the disease rows")

    def age_groups(self) -> IntArray:
        """Records per disease, age group (`age_bin`) and sex."""
        out = np.zeros((self.rows.shape[0], N_AGE_BINS, len(SEXES)), dtype=np.int64)
        for age in range(self.by_age_sex.shape[1]):
            out[:, age_bin(age)] += self.by_age_sex[:, age]
        return out


def count_frequencies(kb: KB, patients: Iterable[Patient]) -> FrequencyCounts:
    columns = {pair: c for c, pair in enumerate(value_columns(kb))}
    rows = np.zeros(kb.n_diseases, dtype=np.int64)
    by_age_sex = np.zeros((kb.n_diseases, 0, len(SEXES)), dtype=np.int64)
    positive = np.zeros((kb.n_diseases, kb.n_evidences), dtype=np.int64)
    value = np.zeros((kb.n_diseases, len(columns)), dtype=np.int64)
    recorded = np.zeros((kb.n_diseases, kb.n_evidences), dtype=np.int64)
    for p in patients:
        d = kb.disease_index[p.pathology]
        if p.age < 0:
            raise ValueError(f"negative age {p.age}")
        if p.age >= by_age_sex.shape[1]:
            by_age_sex = np.pad(by_age_sex, ((0, 0), (0, p.age + 1 - by_age_sex.shape[1]), (0, 0)))
        rows[d] += 1
        by_age_sex[d, p.age, sex_index(p.sex)] += 1
        for code, values in present_values(kb, p.evidences).items():
            j = kb.evidence_index[code]
            positive[d, j] += 1
            for v in values:
                value[d, columns[(j, v)]] += 1
        for code in {code for code, _ in p.evidences}:
            recorded[d, kb.evidence_index[code]] += 1
    return FrequencyCounts(rows=rows, by_age_sex=by_age_sex, positive=positive, value=value, recorded=recorded)
