"""Step 1: load xLAM-60k, filter, and report what survives. No split yet."""
import json
from collections import Counter

import yaml
from huggingface_hub import hf_hub_download

cfg = yaml.safe_load(open("configs/base.yaml"))


def load_raw():
    # plain JSON download: `datasets` pulls in scipy, which is broken on this machine
    path = hf_hub_download(cfg["dataset"], "xlam_function_calling_60k.json", repo_type="dataset")
    return json.load(open(path))


def load_filtered(ds):
    """Examples with exactly 1 call and >=2 distinct-named candidates. Returns (kept, n_answer_missing, n_dup_names)."""
    kept, dropped_missing, dropped_dup = [], 0, 0
    for i, ex in enumerate(ds):
        tools, answers = json.loads(ex["tools"]), json.loads(ex["answers"])
        if len(answers) != 1 or len(tools) < 2:
            continue
        # two candidates sharing a name make name mapping and scoring ambiguous
        if len({t["name"] for t in tools}) != len(tools):
            dropped_dup += 1
            continue
        # the correct call must name one of the candidates, else there's nothing to score
        if answers[0]["name"] not in {t["name"] for t in tools}:
            dropped_missing += 1
            continue
        kept.append({"id": ex.get("id", i), "query": ex["query"], "tools": tools, "answer": answers[0]})
    return kept, dropped_missing, dropped_dup


def print_candidates(examples):
    counts = Counter(len(ex["tools"]) for ex in examples)
    print("candidate-tool count distribution:")
    for k in sorted(counts):
        print(f"  {k:>2} tools: {counts[k]:>6}  ({counts[k] / len(examples):.1%})")
    print(f"chance baseline (mean 1/k): {sum(c / k for k, c in counts.items()) / len(examples):.3f}")


if __name__ == "__main__":
    ds = load_raw()
    kept, dropped_missing, dropped_dup = load_filtered(ds)
    names = {t["name"] for ex in kept for t in ex["tools"]}
    schemas = {json.dumps(t, sort_keys=True) for ex in kept for t in ex["tools"]}
    correct = {ex["answer"]["name"] for ex in kept}

    print(f"total examples:            {len(ds)}")
    print(f"kept (1 call, >=2 tools, unique names): {len(kept)}")
    print(f"dropped (duplicate candidate names): {dropped_dup}")
    print(f"dropped (answer not in candidates): {dropped_missing}")
    print(f"distinct tool names:       {len(names)}")
    print(f"distinct tool schemas:     {len(schemas)}  (same name, different desc/params counted separately)")
    print(f"distinct correct tools:    {len(correct)}")
    print_candidates(kept)
