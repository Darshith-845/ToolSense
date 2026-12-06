"""Step 2: split by tool NAME. Held-out names never appear in train, not even as distractors."""
import json
import random

from prepare import cfg, load_filtered, load_raw, print_candidates

kept, *_ = load_filtered(load_raw())
names = sorted({t["name"] for ex in kept for t in ex["tools"]})  # sorted so the seed alone decides
rng = random.Random(cfg["seed"])
heldout = set(rng.sample(names, round(cfg["heldout_tool_frac"] * len(names))))

train, pool, dropped = [], [], []
for ex in kept:
    cands = {t["name"] for t in ex["tools"]}
    if ex["answer"]["name"] in heldout:
        pool.append(ex)
    elif cands & heldout:
        dropped.append(ex)  # held-out tool only as a distractor
    else:
        train.append(ex)

test = rng.sample(pool, cfg["n_test"])

# leakage check: fail loudly, never warn
train_names = {t["name"] for ex in train for t in ex["tools"]} | {ex["answer"]["name"] for ex in train}
leaked = train_names & heldout
assert not leaked, f"LEAK: {len(leaked)} held-out names in train, e.g. {sorted(leaked)[:5]}"
assert all(ex["answer"]["name"] in heldout for ex in test)
assert len(train) + len(pool) + len(dropped) == len(kept)

for fname, rows in [("train.jsonl", train), ("test.jsonl", test)]:
    with open(f"data/{fname}", "w") as f:
        f.writelines(json.dumps(ex) + "\n" for ex in rows)
json.dump(sorted(heldout), open("data/heldout_tools.json", "w"), indent=0)

print(f"tool names: {len(names)}  held-out: {len(heldout)}")
print(f"train:     {len(train)}")
print(f"test pool: {len(pool)}")
print(f"dropped:   {len(dropped)}  (held-out tool only as distractor)")
print(f"test:      {len(test)}")
print("leakage check: passed (0 held-out names in train)")
print("--- 500 test examples ---")
print_candidates(test)
