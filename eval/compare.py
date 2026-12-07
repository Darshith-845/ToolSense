"""Paired bootstrap for the tool-accuracy difference between two variants of one model.

  python3.11 -m eval.compare --model qwen original renamed
"""
import argparse
import json

import numpy as np

N_RESAMPLES = 1000
SEED = 42


def load(model: str, variant: str) -> dict:
    rows = [json.loads(line) for line in open(f"results/{model}_{variant}.jsonl")]
    return {r["id"]: r["tool_correct"] for r in rows}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_resamples=N_RESAMPLES, seed=SEED) -> dict:
    """a, b: 0/1 arrays aligned by example. Difference is a - b."""
    d = a.astype(float) - b.astype(float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_resamples, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": len(d), "acc_a": a.mean(), "acc_b": b.mean(), "diff": d.mean(),
            "ci95": [lo, hi], "flip_rate": (a != b).mean(),
            "right_a_wrong_b": (a & ~b).mean(), "wrong_a_right_b": (~a & b).mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "gemini"], required=True)
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    ra, rb = load(args.model, args.a), load(args.model, args.b)
    ids = sorted(ra.keys() & rb.keys())
    if len(ids) != len(ra) or len(ids) != len(rb):
        print(f"warning: {len(ra)} vs {len(rb)} rows; comparing the {len(ids)} examples in both")
    a = np.array([ra[i] for i in ids], dtype=bool)
    b = np.array([rb[i] for i in ids], dtype=bool)
    r = paired_bootstrap(a, b)
    print(f"{args.model}: {args.a} - {args.b}, n={r['n']}")
    print(f"  tool accuracy  {args.a} {r['acc_a']:.3f}   {args.b} {r['acc_b']:.3f}")
    print(f"  difference     {r['diff']:+.3f}  95% CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
          f"  ({N_RESAMPLES} resamples, seed {SEED})")
    print(f"  flip rate      {r['flip_rate']:.3f}  (right in {args.a} only {r['right_a_wrong_b']:.3f},"
          f" right in {args.b} only {r['wrong_a_right_b']:.3f})")


if __name__ == "__main__":
    main()
