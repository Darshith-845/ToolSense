"""Step 3: build 5 versions of the 500 test examples.

Each output row keeps the original `answer` and adds `name_map`: {shown name -> original name of the
tool whose description/parameters sit under that shown name}. To score, map the model's chosen name
through name_map and compare with answer["name"]. On shuffled, a pick equal to the answer's ORIGINAL
name means the model followed the name; a pick whose name_map value is the answer means it followed
the description.
"""
import copy
import json
import random
import string

from prepare import cfg


def original(ex, rng):
    return ex["tools"], {t["name"]: t["name"] for t in ex["tools"]}


def renamed(ex, rng):
    fresh = set()
    while len(fresh) < len(ex["tools"]):
        fresh.add("fn_" + "".join(rng.choices(string.ascii_lowercase + string.digits, k=2)))
    fresh = sorted(fresh)
    rng.shuffle(fresh)
    tools = [{**t, "name": n} for t, n in zip(ex["tools"], fresh)]
    return tools, {n: t["name"] for t, n in zip(ex["tools"], fresh)}


def _strip(ex, params_too):
    tools = copy.deepcopy(ex["tools"])
    for t in tools:
        t.pop("description", None)
        if params_too:
            for p in (t.get("parameters") or {}).values():
                if isinstance(p, dict):
                    p.pop("description", None)
    return tools, {t["name"]: t["name"] for t in tools}


def no_tool_desc(ex, rng):
    return _strip(ex, params_too=False)


def no_any_desc(ex, rng):
    return _strip(ex, params_too=True)


def shuffled(ex, rng):
    names = [t["name"] for t in ex["tools"]]
    perm = names[:]
    while any(a == b for a, b in zip(perm, names)):  # retry until a derangement; k>=2 so this ends fast
        rng.shuffle(perm)
    tools = [{**t, "name": n} for t, n in zip(ex["tools"], perm)]
    return tools, {n: orig for n, orig in zip(perm, names)}


VERSIONS = {"original": original, "renamed": renamed, "no_tool_desc": no_tool_desc, "no_any_desc": no_any_desc, "shuffled": shuffled}

if __name__ == "__main__":
    test = [json.loads(line) for line in open("data/test.jsonl")]
    for version, fn in VERSIONS.items():
        rng = random.Random(f'{cfg["seed"]}-{version}')
        rows = []
        for ex in test:
            tools, name_map = fn(ex, rng)
            shown = [t["name"] for t in tools]
            # self-checks: mapping is a bijection onto the original candidates, answer recoverable
            assert sorted(name_map) == sorted(shown) and len(set(shown)) == len(shown)
            assert sorted(name_map.values()) == sorted(t["name"] for t in ex["tools"])
            assert ex["answer"]["name"] in name_map.values()
            if version == "shuffled":
                assert all(k != v for k, v in name_map.items()), "not a derangement"
            if version in ("no_tool_desc", "no_any_desc"):
                assert not any("description" in t for t in tools)
                # parameter names, types and defaults untouched
                assert all(t["parameters"].keys() == o["parameters"].keys() for t, o in zip(tools, ex["tools"]))
            if version == "no_tool_desc":
                assert all(t["parameters"] == o["parameters"] for t, o in zip(tools, ex["tools"]))
            if version == "no_any_desc":
                assert not any("description" in p for t in tools for p in (t.get("parameters") or {}).values() if isinstance(p, dict))
            rows.append({**ex, "version": version, "tools": tools, "name_map": name_map})
        with open(f"data/test_{version}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"{version:16s} {len(rows)} rows -> data/test_{version}.jsonl")
