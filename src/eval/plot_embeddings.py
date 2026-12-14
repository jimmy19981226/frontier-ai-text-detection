"""Map each detector's passage representations (from src.eval.extract_embeddings).

x = the detector's AI-minus-human margin, i.e. the representation projected on the
score layer's decision direction; the dashed line is the default threshold (0).
y = the largest remaining variation (first principal component after removing the
decision direction). Also prints where each group sits between the human and weak-AI
centers, both along the decision direction and in the full representation space.

  python src/eval/plot_embeddings.py qwen3-1.7b-lora-e1 qwen3-1.7b-lora-e1-plus-kimi --labels "A" "B"
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EMB = ROOT / "report/embeddings"
FIG = ROOT / "report/figures"
# Validated categorical palette (fixed order); shapes give a second, color-free cue.
GROUPS = [("human", "#257de0", "o"), ("weak AI", "#f47230", "s"), ("gpt-oss", "#00b894", "^"),
          ("Claude", "#ee7fac", "D"), ("Kimi", "#f2a600", "v")]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def position(values, groups, name):
    """Group mean on a 0 (human center) to 1 (weak-AI center) scale."""
    h, a = values[groups == "human"].mean(0), values[groups == "weak AI"].mean(0)
    g = values[groups == name].mean(0)
    if values.ndim == 1:
        return float((g - h) / (a - h))
    return float(np.linalg.norm(g - h) / (np.linalg.norm(g - h) + np.linalg.norm(g - a)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--out", default="embedding_maps")
    args = ap.parse_args()
    labels = args.labels or args.runs
    data = [np.load(EMB / f"{r}.npz") for r in args.runs]

    fig, axes = plt.subplots(1, len(data), figsize=(4.2 * len(data), 4.4), sharey=False)
    axes = np.atleast_1d(axes)
    rows = []
    for ax, d, label in zip(axes, data, labels):
        v, m, groups = d["vectors"], d["margins"], d["group"]
        u = d["direction"] / np.linalg.norm(d["direction"])
        centered = v - v.mean(0)
        rest = centered - np.outer(centered @ u, u)
        pc = np.linalg.svd(rest, full_matrices=False)[2][0]
        y = rest @ pc
        ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=1)
        for name, color, marker in GROUPS:
            sel = groups == name
            ax.scatter(m[sel], y[sel], s=9, c=color, marker=marker, alpha=0.55, linewidths=0, label=name, zorder=2)
        ax.set_title(label, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Detector margin (AI − human logit)", color=MUTED, fontsize=9)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(color=GRID, lw=0.6, zorder=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(0.5, 0.02, "default threshold", transform=ax.get_xaxis_transform(), color=MUTED, fontsize=7.5, ha="left")
        for name, _, _ in GROUPS:
            rows.append({"detector": label, "group": name,
                         "called_AI": f"{np.mean(m[groups == name] > 0):.3f}",
                         "pos_decision_dir": f"{position(m, groups, name):.3f}",
                         "pos_full_space": f"{position(v, groups, name):.3f}"})
    axes[0].set_ylabel("Largest other variation (PC1)", color=MUTED, fontsize=9)
    handles = [plt.Line2D([], [], marker=mk, ls="", color=c, markersize=6, label=n) for n, c, mk in GROUPS]
    fig.legend(handles=handles, loc="upper center", ncol=len(GROUPS), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{args.out}.png", dpi=200, bbox_inches="tight")
    with (FIG / f"{args.out}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'detector':<12}{'group':<10}{'called AI':>10}{'decision dir':>14}{'full space':>12}   (0 = human center, 1 = weak-AI center)")
    for r in rows:
        print(f"{r['detector']:<12}{r['group']:<10}{float(r['called_AI']):>10.0%}{r['pos_decision_dir']:>14}{r['pos_full_space']:>12}")
    print(f"Saved {FIG / args.out}.png and .csv")


if __name__ == "__main__":
    main()
