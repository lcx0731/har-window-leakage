"""Command-line report for the matched study and untouched participant split."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .dataset import load
from .experiment import METHODS, study


def plot(report, path):
    matched = report["matched"]
    records = matched["target_accuracies_sorted_by_unseen"]
    scores = np.array([[row[m] for m in METHODS] for row in records]) * 100
    means = scores.mean(axis=0)
    gray, navy, teal, orange = "#516675", "#152F45", "#007469", "#B64E1F"
    with plt.rc_context({"font.size": 10, "text.color": navy, "axes.labelcolor": gray,
                         "xtick.color": gray, "ytick.color": gray}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.9), gridspec_kw={"width_ratios": [1.22, 1]})
        fig.subplots_adjust(left=.079, right=.96, top=.70, bottom=.224, wspace=.25)
        fig.text(.055, .90, "How well does activity recognition generalize to new people?",
                 weight="bold", fontsize=20)
        fig.text(.055, .825, "UCI HAR training split   /   21 participants   /   420 matched comparisons   /   "
                 "1-nearest neighbor", color=gray, fontsize=11)
        for ax in (a, b):
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=8)
            ax.grid(axis="y", color="#DBE4EB", lw=.8)
        a.set_title("A    Accuracy on the same evaluation windows", loc="left",
                    pad=12, color=navy, fontsize=11, weight="bold")
        a.set_xlim(-.25, 2.27)
        a.set_ylim(55, 107)
        a.set_yticks(range(60, 101, 10))
        a.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        a.plot(np.arange(3), scores.T, "o-", color="#91A6B6", lw=1.0, ms=3.1, alpha=.65)
        a.plot(np.arange(3), means, "o-", color=navy, lw=3.0, ms=7)
        for i, value in enumerate(means):
            a.text(i, 102.3, f"{value:.2f}%", ha="center", color=navy, weight="bold", fontsize=11)
        a.set_xticks([0, 1, 2], ["Same person\noverlap allowed", "Same person\noverlap removed",
                                  "New person\nno target rows"])
        b.set_title("B    Accuracy differences by participant", loc="left",
                    pad=12, color=navy, fontsize=11, weight="bold")
        b.axhline(0, color=navy, linestyle="--", lw=1)
        for col, color in enumerate([teal, orange]):
            delta = scores[:, col] - scores[:, col + 1]
            order = np.argsort(delta, kind="stable")
            # Horizontal displacement separates nearby observations visually.
            x = col + (np.arange(len(delta)) * 8 % len(delta) - 10) * .016
            b.scatter(x, delta[order], s=32, color=color, ec="white", lw=.6, alpha=.88)
            b.plot([col - .23, col + .23], [delta.mean()] * 2, color=navy, lw=2.5)
            b.text(col, 34, f"{delta.mean():+.2f} pp", ha="center", weight="bold", color=color, fontsize=11)
        b.set_xlim(-.52, 1.52)
        b.set_ylim(-5, 37)
        b.set_yticks([0, 10, 20, 30], ["0", "+10 pp", "+20 pp", "+30 pp"])
        b.set_xticks([0, 1], ["Allowed minus\nremoved", "Removed minus\nnew person"])
        fig.text(.055, .045, "Light lines and dots show participant averages. Dark lines show means. "
                 "Differences are in percentage points (pp).", color=gray, fontsize=9.6)
        fig.savefig(path, dpi=150, metadata={"Software": "harcheck"})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".har.zip"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    report = study(*load(args.archive))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot(report, args.output / "comparison.png")
    for method, value in report["matched"]["accuracy"].items():
        print(f"{method:>12} {value:7.2%}")
    independent = report["official"]
    print(f"UCI holdout  {independent['accuracy']:.2%} "
          f"({independent['correct']}/{independent['test_windows']} windows)")


if __name__ == "__main__":
    main()
