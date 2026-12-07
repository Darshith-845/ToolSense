import json

import numpy as np

from eval.compare import paired_bootstrap
from eval.run import score, to_schema

SHUF = {"name_map": {"a": "b", "b": "a", "c": "c2"}, "answer": {"name": "a", "arguments": {"x": 1}}}


def test_score_shuffled():
    by_desc = score(SHUF, {"name": "b", "arguments": {"x": 1.0}}, "shuffled")
    assert by_desc["followed_description"] and by_desc["exact_match"] and not by_desc["followed_name"]
    by_name = score(SHUF, {"name": "a", "arguments": {"x": 1}}, "shuffled")
    assert by_name["followed_name"] and not by_name["tool_correct"] and not by_name["exact_match"]
    invented = score(SHUF, {"name": "zzz", "arguments": {}}, "shuffled")
    assert invented["invented_tool"] and invented["neither"] and not invented["parse_fail"]
    fail = score(SHUF, None, "shuffled")
    assert fail["parse_fail"] and fail["neither"] and not fail["invented_tool"]


def test_exact_match_is_strict_on_strings():
    assert not score(SHUF, {"name": "b", "arguments": {"x": "1"}}, "renamed")["exact_match"]


def test_to_schema():
    tool = {"name": "f", "parameters": {
        "n": {"type": "int", "description": "count"},
        "xs": {"type": "List[Tuple[float, float]]"},
        "s": {"type": "str, optional", "default": "a"},
        "u": {"type": "List[Union[int, float]]"}}}
    s = to_schema(tool)
    assert "description" not in s  # absent stays absent (no_tool_desc / no_any_desc)
    p = s["parameters"]
    assert p["required"] == ["n", "xs", "u"]
    assert p["properties"]["n"] == {"type": "integer", "description": "count"}
    assert p["properties"]["xs"] == {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}
    assert p["properties"]["s"] == {"type": "string", "default": "a"}
    assert p["properties"]["u"] == {"type": "array", "items": {"type": "number"}}


def test_every_test_type_converts():
    for line in open("data/test_original.jsonl"):
        for t in json.loads(line)["tools"]:
            json.dumps(to_schema(t))


def test_paired_bootstrap():
    a = np.array([1, 1, 1, 0] * 50, dtype=bool)
    b = np.array([1, 0, 1, 0] * 50, dtype=bool)
    r = paired_bootstrap(a, b)
    assert r["diff"] == 0.25 and r["flip_rate"] == 0.25
    assert r["ci95"][0] < 0.25 < r["ci95"][1]
    assert paired_bootstrap(a, b) == r  # fixed seed
