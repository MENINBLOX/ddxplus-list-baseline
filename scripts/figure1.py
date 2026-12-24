"""Draw Figure 1 of the paper, accuracy by number of questions, from the stored test results.

    uv run --with matplotlib python scripts/figure1.py figure1.png [FONT_FILE]

The labels are Korean: FONT_FILE is a font that holds Hangul, needed where matplotlib's default font does not.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

SERIES = (
    ("P2-value-agesex", "P2: train 빈도, 증상의 값, 나이·성별", "#00b894", "s"),
    ("P2-binary", "P2: train 빈도, 이진 답", "#f47230", "^"),
    ("P1", "P1: 공개 질환 목록만", "#257de0", "o"),
)


def main() -> None:
    if len(sys.argv) > 2:
        font_manager.fontManager.addfont(sys.argv[2])
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=sys.argv[2]).get_name()
    plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False})
    runs = json.loads((Path(__file__).resolve().parents[1] / "results/test/main.json").read_text())
    fig, ax = plt.subplots(figsize=(4.04, 3.0), dpi=300)
    for key, label, color, marker in SERIES:
        accuracy = [100 * v for v in runs[key]["curve"]["gtpa1"]]
        style = {"color": color, "marker": marker, "markevery": 5, "markersize": 5, "markeredgecolor": "white"}
        ax.plot(range(31), accuracy, linewidth=2, label=label, clip_on=False, zorder=3, **style)
    ax.set(xlim=(0, 30), ylim=(20, 100), xlabel="초기 evidence 뒤의 질문 수", ylabel="정확도(%)")
    ax.set_xticks(range(0, 31, 5))
    ax.set_yticks(range(20, 101, 20))
    ax.grid(axis="y", color="#e3e3e3", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(sys.argv[1])


if __name__ == "__main__":
    main()
