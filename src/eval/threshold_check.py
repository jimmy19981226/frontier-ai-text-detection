"""Is the default decision threshold (margin > 0) in the wrong place for Claude?

For each run, the Claude test predictions are split 100 times into two stratified
halves. The threshold with the best macro-F1 on one half is applied to the other.
Comparing default and tuned thresholds separates "cannot rank Claude above human"
from "ranks it correctly but the line is misplaced".

  python -m src.eval.threshold_check            # experiment-2 runs (A, B, C x 3 seeds)
  python -m src.eval.threshold_check --runs A=qwen3-1.7b-lora-e1 D=qwen3-1.7b-lora-e1-only-kimi
"""
import argparse
import json
import random
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = {"A": "qwen3-1.7b-lora-e1", "C": "qwen3-1.7b-lora-e1-plus-gpt-oss", "B": "qwen3-1.7b-lora-e1-plus-kimi"}
SEEDS = (42, 43, 44)


def scores(labels, predicted):
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predicted))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predicted))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predicted))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predicted))
    f1_ai = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    f1_h = 2 * tn / (2 * tn + fn + fp) if tn else 0.0
    return {"f1": (f1_ai + f1_h) / 2, "recall": tp / (tp + fn), "fpr": fp / (fp + tn)}


def best_threshold(rows):
    """Threshold (predict AI if margin > t) with the best macro-F1, midway between scores."""
    margins = sorted({r["margin"] for r in rows})
    cuts = [margins[0] - 1] + [(a + b) / 2 for a, b in zip(margins, margins[1:])]
    labels = [r["label"] for r in rows]
    return max(cuts, key=lambda t: scores(labels, [int(r["margin"] > t) for r in rows])["f1"])


def check(rows, splits, seed):
    rng = random.Random(seed)
    humans = [r for r in rows if r["label"] == 0]
    ais = [r for r in rows if r["label"] == 1]
    out = {"default": [], "tuned": [], "threshold": []}
    for _ in range(splits):
        rng.shuffle(humans)
        rng.shuffle(ais)
        tune = humans[: len(humans) // 2] + ais[: len(ais) // 2]
        test = humans[len(humans) // 2:] + ais[len(ais) // 2:]
        t = best_threshold(tune)
        labels = [r["label"] for r in test]
        out["default"].append(scores(labels, [int(r["margin"] > 0) for r in test]))
        out["tuned"].append(scores(labels, [int(r["margin"] > t) for r in test]))
        out["threshold"].append(t)
    mean = lambda key, metric: st.mean(s[metric] for s in out[key])
    return {"default_f1": mean("default", "f1"), "default_recall": mean("default", "recall"),
            "tuned_f1": mean("tuned", "f1"), "tuned_recall": mean("tuned", "recall"),
            "tuned_fpr": mean("tuned", "fpr"), "threshold": st.mean(out["threshold"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", help="NAME=checkpoint_dir_name pairs (seeds 43/44 add -s43/-s44)")
    ap.add_argument("--test", default="test_unseen_claude.jsonl")
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--out", type=Path, default=ROOT / "report/results/threshold_check.json")
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.runs) if args.runs else DEFAULT_RUNS

    results = {}
    print(f"{'run':<4}{'seed':>5}{'default F1':>12}{'tuned F1':>10}{'default rec':>13}{'tuned rec':>11}{'tuned FPR':>11}{'threshold':>11}")
    for name, base in runs.items():
        for seed in SEEDS:
            path = ROOT / "checkpoints" / (base if seed == 42 else f"{base}-s{seed}") / "predictions" / args.test
            if not path.exists():
                print(f"{name:<4}{seed:>5}  missing {path.relative_to(ROOT)}")
                continue
            rows = [json.loads(line) for line in path.open() if line.strip()]
            r = check(rows, args.splits, seed)
            results[f"{name}-s{seed}"] = r
            print(f"{name:<4}{seed:>5}{r['default_f1']:>12.4f}{r['tuned_f1']:>10.4f}{r['default_recall'] * 100:>12.1f}%"
                  f"{r['tuned_recall'] * 100:>10.1f}%{r['tuned_fpr'] * 100:>10.1f}%{r['threshold']:>11.2f}")
    print()
    for name in runs:
        rs = [results[k] for k in results if k.startswith(f"{name}-s")]
        if len(rs) < 2:
            continue
        f = lambda key: f"{st.mean(r[key] for r in rs):.4f} ± {st.stdev(r[key] for r in rs):.4f}"
        print(f"{name}: default F1 {f('default_f1')} | tuned F1 {f('tuned_f1')} | "
              f"tuned recall {st.mean(r['tuned_recall'] for r in rs) * 100:.1f}% | tuned FPR {st.mean(r['tuned_fpr'] for r in rs) * 100:.1f}%")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
