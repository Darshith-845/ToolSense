"""Step 1: load xLAM-60k, filter, and report what survives. No split yet."""
import json
from collections import Counter

import yaml
from huggingface_hub import hf_hub_download

cfg = yaml.safe_load(open("configs/base.yaml"))
# plain JSON download: `datasets` pulls in scipy, which is broken on this machine
ds = json.load(open(hf_hub_download(cfg["dataset"], "xlam_function_calling_60k.json", repo_type="dataset")))

kept, dropped_missing = [], 0
for ex in ds:
    tools, answers = json.loads(ex["tools"]), json.loads(ex["answers"])
    if len(answers) != 1 or len(tools) < 2:
        continue
    # the correct call must name one of the candidates, else there's nothing to score
    if answers[0]["name"] not in {t["name"] for t in tools}:
        dropped_missing += 1
        continue
    kept.append((tools, answers[0]))

names = {t["name"] for tools, _ in kept for t in tools}
schemas = {json.dumps(t, sort_keys=True) for tools, _ in kept for t in tools}
correct = {a["name"] for _, a in kept}
counts = Counter(len(tools) for tools, _ in kept)

print(f"total examples:            {len(ds)}")
print(f"kept (1 call, >=2 tools):  {len(kept)}")
print(f"dropped (answer not in candidates): {dropped_missing}")
print(f"distinct tool names:       {len(names)}")
print(f"distinct tool schemas:     {len(schemas)}  (same name, different desc/params counted separately)")
print(f"distinct correct tools:    {len(correct)}")
print("candidate-tool count distribution:")
for k in sorted(counts):
    print(f"  {k:>2} tools: {counts[k]:>6}  ({counts[k] / len(kept):.1%})")
print(f"chance baseline (mean 1/k): {sum(c / k for k, c in counts.items()) / len(kept):.3f}")
