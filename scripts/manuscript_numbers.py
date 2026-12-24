"""Print the paper's tables and in-text figures of this study from the stored results.

    python3 scripts/manuscript_numbers.py [RESULTS_DIR]        # default: results

Nothing is run again; every number is read from the files under RESULTS_DIR (and the BED statistics file and the
manifests, for the disease shares of the train split and the duplicated test patients). Standard library only.
"""

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
P2 = {
    "P2-binary": "P2, 이진",
    "P2-binary-agesex": "P2, 이진, 나이·성별",
    "P2-value": "P2, 값",
    "P2-value-agesex": "P2, 값, 나이·성별",
}
OFFICIAL = "B-BED-official-"


def load(name: str) -> Any:
    return json.loads((RESULTS / name).read_text())


main, base, hierarchy = load("test/main.json"), load("test/baselines.json"), load("test/hierarchy.json")
bed_official, off_list = load("test/bed_official.json"), load("test/off_list.json")
v_base, ablations = load("validation/baselines.json"), load("validation/ablations.json")
properties = load("dataset_properties.json")


def pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}"


def ci(d: dict[str, float], scale: float = 100, sign: str = "") -> str:
    value = d["estimate"] if "estimate" in d else d["mean"]
    return f"{scale * value:{sign}.2f} ({scale * d['low']:{sign}.2f}, {scale * d['high']:{sign}.2f})"


def row(*cells: object) -> None:
    print("| " + " | ".join(str(c) for c in cells) + " |")


def head(title: str, *cells: str) -> None:
    print(f"\n## {title}\n")
    if cells:
        row(*cells)
        row(*("---" for _ in cells))


head(
    "표 1. 공식 test 전체의 정확도와 evidence 수",
    "에이전트",
    "정확도, %",
    "상위 3, %",
    "evidence 수",
    "중앙값 / 95백분위",
)
for key, label in {"P1": "P1, 이진", **P2}.items():
    s = main[key]["stop"]
    il = s["il"]
    row(label, ci(s["gtpa1"]), pct(s["gtpa3_official"]["estimate"]), ci(il, 1), f"{il['median']:.0f} / {il['p95']:.0f}")

head("표 2. 응답 규칙이 BED에 주는 영향 (test)", "조건", "정확도, %", "evidence 수")
for key, label in {
    "B-BED": "원래 시뮬레이터 (재구현)",
    OFFICIAL + "list_consistent": "공식 규칙 적용판",
    OFFICIAL + "default_value": "적용판과 같은 답, 질문은 원래 확률표",
    OFFICIAL + "uninformative": "공식 규칙, 음성 답은 정보 없음",
    OFFICIAL + "literal": "공식 규칙으로 답하고 확률표는 원래대로",
    "P2-value": "P2, 값",
    "P2-value-stop-utility": "P2, 값, BED의 종료 기준",
}.items():
    s = bed_official[key]["stop"]
    row(label, ci(s["gtpa1"]), f"{s['il']['mean']:.2f}")

head("표 3. P1의 절제 결과 (validation)", "바꾼 요소", "정확도, %", "차이, %p", "evidence 수")
s = ablations["references"]["P1"]["stop"]
row("P1", pct(s["gtpa1"]["estimate"]), "", f"{s['il']['mean']:.2f}")
seeds = [r["stop"] for r in v_base["B2"]["seeds"].values()]
for label, entry in (
    ("양성 답만 반영", ablations["A1"]["positive_only"]),
    ("음성 답만 반영", ablations["A1"]["negative_only"]),
    ("ε = 0.1", ablations["A3"]["0.1"]),
    ("ε = 1e-2", ablations["A3"]["0.01"]),
    ("ε = 1e-9", ablations["A3"]["1e-09"]),
    ("train 사전확률", ablations["A2"]["train_prior"]),
    ("후보 목록에 가장 많은 질문", ablations["A5"]["coverage"]),
    ("후보 목록에서 무작위 질문", None),
    ("train에서 가장 잦은 질문", v_base["B6"]["P1"]),
    ("상위가 양성일 때만 하위 질문", ablations["A4"]["parent_first"]),
    ("하위 질문 없음", ablations["A4"]["no_children"]),
):
    if entry is None:
        mean = sum(r["gtpa1"]["estimate"] for r in seeds) / len(seeds)
        il_mean = sum(r["il"]["mean"] for r in seeds) / len(seeds)
        row(label, pct(mean), f"{100 * (mean - s['gtpa1']['estimate']):+.2f}", f"{il_mean:.2f}")
        continue
    e = entry["stop"]
    difference = ci(entry["against"]["P1"]["stop"]["gtpa1_diff_interval"], sign="+")
    row(label, pct(e["gtpa1"]["estimate"]), difference, f"{e['il']['mean']:.2f}")

head(
    "표 4. 목록 밖 양성 항목을 넣은 시험 (test)",
    "에이전트",
    "넣은 수",
    "전체, %",
    "물은 환자, 명 (%)",
    "넣기 전, %",
    "넣은 뒤, %",
)
for key, label in (("P1", "P1, ε = 1e-4"), ("P1-eps-1e-2", "P1, ε = 1e-2"), ("P2-binary", "P2, 이진")):
    row(label, 0, pct(off_list[key]["0"]["gtpa1"]["estimate"]), "", "", "")
    for k in ("1", "3"):
        r = off_list[key][k]
        asked = f"{r['asked']['n']:,} ({pct(r['asked']['share'], 1)})"
        before, after = (pct(r[f"asked_{when}"]["gtpa1"]["estimate"], 1) for when in ("before", "after"))
        row(label, k, pct(r["all"]["gtpa1"]["estimate"]), asked, before, after)

head("그림 1. 질문 수에 따른 정확도 (test)", "질문 수", "P1", "P2, 이진", "P2, 값, 나이·성별")
for k in (0, 5, 10, 15, 20, 25, 30):
    row(k, *(pct(main[m]["curve"]["gtpa1"][k]) for m in ("P1", "P2-binary", "P2-value-agesex")))

head("본문의 수치")


def note(label: str, value: object) -> None:
    print(f"- {label}: {value}")


def goodness_of_fit(counts: dict[str, int], shares: dict[str, float]) -> float:
    n = sum(counts.values())
    return sum((counts[d] - n * shares[d]) ** 2 / (n * shares[d]) for d in shares)


stats = json.loads((ROOT / "reference/casande_bed/ddxplus_bed_stats_4.json").read_text())
train_share = {d: s["prior"] for d, s in stats.items()}
by_split = {
    "validation": {d: r["n"] for d, r in load("validation/main.json")["P1"]["by_disease"].items()},
    "test": {d: r["n"] for d, r in main["P1"]["by_disease"].items()},
}
for split in ("validation", "test"):
    p = load(f"{split}/properties.json")
    note(f"{split}: 정답 질환의 목록 밖에 양성 evidence가 있는 환자", p["outside_support"])
    note(f"{split}: 목록 대조로 정답 질환 하나만 남는 환자, %", pct(p["unique"]["share"]))
    note(
        f"{split}: 질환 분포의 적합도 χ² (train 기준, 자유도 48)",
        f"{goodness_of_fit(by_split[split], train_share):.1f}",
    )
rhinitis = "Rhinite allergique"
shares = [train_share[rhinitis], *(c[rhinitis] / sum(c.values()) for c in by_split.values())]
note("알레르기성 부비동염의 비율 (train, validation, test), %", ", ".join(pct(x) for x in shares))
train = properties["train"]
note("train: 목록 밖 양성 환자", train["outside_support"])
note("목록 항목 / train에서 한 번도 양성이 아닌 항목", f"{train['list_entries']} / {train['never_positive']}")
note("감별진단 레이블의 1위가 정답 질환인 validation 환자, %", pct(properties["validation"]["gold_is_top"]["share"]))
dedup = json.loads((ROOT / "manifests/T-dedup.json").read_text())
note("train 환자와 기록이 같은 test 환자", dedup["selection"]["excluded"])
note("그 환자를 뺀 P1의 정확도, %", pct(main["P1"]["subsets"]["T-dedup"]["stop"]["gtpa1"]["estimate"]))
tried = [json.loads(line) for line in (RESULTS / "validation/configs_tried.jsonl").read_text().splitlines()]
candidates = [t["stop"]["gtpa1"]["estimate"] for t in tried if t["role"] == "selection"]
note(f"P1 후보 {len(candidates)}개의 validation 정확도, %", f"{pct(min(candidates))}-{pct(max(candidates))}")
wider = [t for t in tried if t["policy"] == "P1" and t["config"] == {"alpha": 0.5, "eps": 1e-05, "tau": 0.99}]
note("ε를 한 단계 더 줄인 validation 정확도, %", pct(wider[0]["stop"]["gtpa1"]["estimate"]))
lost = {d: r["n"] * (1 - r["gtpa1"]) for d, r in main["P1"]["by_disease"].items()}
acute = "Rhinosinusite aigue"
note(
    "급성 부비동염의 정확도 / 전체 오답에서 차지하는 몫, %",
    f"{pct(main['P1']['by_disease'][acute]['gtpa1'], 1)} / {pct(lost[acute] / sum(lost.values()), 0)}",
)
ladder = main["ladder"]["P2-binary - P1"]
note("P2 이진 - P1: 정확도, %p", ci(ladder["stop"]["gtpa1_diff_interval"]))
note("P2 이진 - P1: evidence 수", ci(ladder["stop"]["il_diff"], 1))
for k in ("5", "10", "30"):
    note(f"P2 이진 - P1, 질문 {k}개: 정확도, %p", ci(ladder[k]["gtpa1_diff_interval"]))
answers = base["B-BED"]["answer_differences"]
note(
    "공식 규칙으로 음성인 답을 BED의 시뮬레이터에서 양성으로 받은 환자, %",
    pct(answers["patients_with_difference_share"], 1),
)
for pair in (f"{OFFICIAL}list_consistent - B-BED", "B-BED - P2-value-stop-utility"):
    note(f"{pair}: 정확도, %p", ci(bed_official["comparisons"][pair]["stop"]["gtpa1_diff_interval"]))
rung = main["ladder"]["B-BED - P2-value"]["stop"]
note("B-BED - P2-value: 정확도, %p / evidence 수", f"{ci(rung['gtpa1_diff_interval'])} / {ci(rung['il_diff'], 1)}")
both = off_list["asked_by_both"]["1"]
after = [pct(both[m]["after"]["gtpa1"]["estimate"], 1) for m in ("P1", "P1-eps-1e-2")]
note("두 ε 설정이 모두 넣은 항목을 물은 환자 / 넣은 뒤의 정확도, %", f"{both['n']:,} / {after[0]}, {after[1]}")
plain, wide = off_list["P1"]["0"], off_list["P1-eps-1e-2"]["0"]
note(
    "ε = 1e-2의 정확도 차이, %p / evidence 차이",
    f"{100 * (wide['gtpa1']['estimate'] - plain['gtpa1']['estimate']):+.2f}"
    f" / {wide['il']['mean'] - plain['il']['mean']:+.2f}",
)
for key in ("P1", *P2):
    c = hierarchy[key]["against"][key]["stop"]
    note(
        f"암묵 응답, {key}: 정확도 차이, %p / evidence 차이",
        f"{ci(c['gtpa1_diff_interval'])} / {c['il_diff']['estimate']:+.2f}",
    )
for key in ("P1", "P2-binary", "P2-value-agesex"):
    note(f"StreamBench 표본, {key}, %", ci(main[key]["subsets"]["T-streambench"]["stop"]["gtpa1"]))
for key in ("P1", "P2-binary"):
    tau = [t["gtpa1"]["estimate"] for t in main[key]["tau_sensitivity"].values()]
    note(f"τ 0.9-0.999에서 {key}의 정확도, %", f"{pct(min(tau))}-{pct(max(tau))}")
f1 = [main[k]["stop"]["ddf1"]["estimate"] for k in ("P1", *P2)] + [
    base["B-BED"]["stats_file"]["stop"]["ddf1"]["estimate"]
]
note("감별진단 레이블과의 일치 (F1), %", f"{pct(min(f1), 1)}-{pct(max(f1), 1)}")
note(
    "양성 답만 반영, 동점을 공개 자료의 순서로 푼 정확도, %",
    pct(ablations["A1"]["positive_only"]["stop"]["gtpa1_fixed"]["estimate"]),
)
