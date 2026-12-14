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
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
EMB = ROOT / "report/embeddings"
FIG = ROOT / "report/figures"
# Validated categorical palette (fixed order); shapes give a second, color-free cue.
GROUPS = [("human", "#257de0", "o"), ("weak AI", "#f47230", "s"), ("gpt-oss", "#00b894", "^"),
          ("Claude", "#ee7fac", "D"), ("Kimi", "#f2a600", "v")]
LEGEND = {"human": "Human", "weak AI": "Weak AI (Llama, Gemma, OLMo, Phi)", "gpt-oss": "gpt-oss-120b",
          "Claude": "Claude Opus 5.5 (unseen)", "Kimi": "Kimi K2.6"}
DRAW_ORDER = ["weak AI", "gpt-oss", "Kimi", "human", "Claude"]  # Claude on top
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def use_sans():
    for f in ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"):
        path = Path("/usr/share/fonts/liberation-sans") / f
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.titlesize": 10,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})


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
    ap.add_argument("--labels", nargs="+", help="Panel titles; use '|' to add a second, lighter line")
    ap.add_argument("--out", default="embedding_maps")
    ap.add_argument("--cols", type=int, help="Panels per row (default: all in one row)")
    args = ap.parse_args()
    use_sans()
    labels = args.labels or args.runs
    data = [np.load(EMB / f"{r}.npz") for r in args.runs]

    cols = args.cols or len(data)
    nrows = -(-len(data) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(3.6 * cols, 3.3 * nrows + 0.6), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(data):]:
        ax.set_visible(False)
    lo = min(float(d["margins"].min()) for d in data)
    hi = max(float(d["margins"].max()) for d in data)
    pad = 0.04 * (hi - lo)
    xlim = (lo - pad, hi + pad)
    rows = []
    for i, (ax, d, label) in enumerate(zip(axes, data, labels)):
        v, m, groups = d["vectors"], d["margins"], d["group"]
        u = d["direction"] / np.linalg.norm(d["direction"])
        centered = v - v.mean(0)
        rest = centered - np.outer(centered @ u, u)
        pc = np.linalg.svd(rest, full_matrices=False)[2][0]
        y = rest @ pc
        y = y / y.std()
        if y[groups == "human"].mean() < 0:
            y = -y  # orient every panel with the human cloud at the top
        ax.axvspan(xlim[0], 0, color="#f4f7fb", zorder=0, lw=0)
        ax.axvline(0, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for name in DRAW_ORDER:
            color, marker = next((c, mk) for n, c, mk in GROUPS if n == name)
            sel = groups == name
            big = name == "Claude"
            ax.scatter(m[sel], y[sel], s=11 if big else 7, c=color, marker=marker, alpha=0.75 if big else 0.45,
                       linewidths=0, zorder=4 if big else 2, rasterized=True)
        title, _, sub = label.partition("|")
        ax.set_title(f"({chr(97 + i)}) {title.strip()}", color=INK, loc="left", fontweight="bold", pad=14 if sub else 6)
        if sub:
            ax.text(0, 1.015, sub.strip(), transform=ax.transAxes, color=MUTED, fontsize=8.5, va="bottom")
        caught = np.mean(m[groups == "Claude"] > 0)
        ax.text(0.98, 0.97, f"Claude called AI: {caught:.0%}", transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d6dfe9", lw=0.6))
        ax.text(0.01, 0.02, "← human", transform=ax.transAxes, color=MUTED, fontsize=7.5)
        ax.text(0.99, 0.02, "AI →", transform=ax.transAxes, color=MUTED, fontsize=7.5, ha="right")
        ax.set_xlim(*xlim)
        ax.tick_params(colors=MUTED, labelsize=8, length=2)
        ax.grid(color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        if i // cols == nrows - 1 or i + cols >= len(data):
            ax.set_xlabel("Detector margin (AI − human logit)", color=MUTED)
        if i % cols == 0:
            ax.set_ylabel("Other variation (PC1, standardized)", color=MUTED)
        for name, _, _ in GROUPS:
            rows.append({"detector": f"{title.strip()}, {sub.strip()}".strip(", "), "group": name,
                         "called_AI": f"{np.mean(m[groups == name] > 0):.3f}",
                         "pos_decision_dir": f"{position(m, groups, name):.3f}",
                         "pos_full_space": f"{position(v, groups, name):.3f}"})
    handles = [plt.Line2D([], [], marker=mk, ls="", color=c, markersize=6, label=LEGEND[n]) for n, c, mk in GROUPS]
    handles.append(plt.Line2D([], [], color=MUTED, lw=0.9, ls=(0, (4, 3)), label="Default threshold (margin = 0)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.6, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()), h_pad=1.6, w_pad=1.2)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{args.out}.png", dpi=300)
    fig.savefig(FIG / f"{args.out}.pdf", dpi=300)
    with (FIG / f"{args.out}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'detector':<12}{'group':<10}{'called AI':>10}{'decision dir':>14}{'full space':>12}   (0 = human center, 1 = weak-AI center)")
    for r in rows:
        print(f"{r['detector']:<12}{r['group']:<10}{float(r['called_AI']):>10.0%}{r['pos_decision_dir']:>14}{r['pos_full_space']:>12}")
    print(f"Saved {FIG / args.out}.png, .pdf, and .csv")


if __name__ == "__main__":
    main()
