# eval/parse.py
import json
import re

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_decoder = json.JSONDecoder()


def _decode_all(s: str) -> list:
    """Return every top-level JSON object found in s, left to right."""
    found = []
    i = 0
    while True:
        i = s.find("{", i)
        if i == -1:
            return found
        # TODO: try _decoder.raw_decode(s, i)
        try:
            obj, end = _decoder.raw_decode(s, i)
        except json.JSONDecodeError:
            return found    # broken JSON: stop, don't look inside it
        
        found.append(obj)
        i = end             # skip past the object just decoded

        #   success -> append obj, set i = end (skip what you just parsed)
        #   json.JSONDecodeError -> i += 1 and keep scanning




def _normalize(obj) -> dict | None:
    """Turn one decoded object into {"name", "arguments"} or None."""
    # TODO: must be a dict with a str "name"
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")

    if not isinstance(name, str):
        return None

    # TODO: args = obj.get("arguments", obj.get("parameters", {}))
    args = obj.get("arguments", obj.get("parameters", {}))
    # TODO: if args is a str -> json.loads it (on failure return None)
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None

    # TODO: if args is not a dict -> return None
    if not isinstance(args , dict):
        return None
    # TODO: return {"name": ..., "arguments": args}

    return {"name": name , "arguments": args}


def parse_call(text: str) -> dict | None:
    """Return {"name", "arguments", "n_calls"} for the FIRST call, else None.
    No repair: if the first call is broken, it's a parse failure."""
    blocks = TOOL_CALL_RE.findall(text)

    if blocks:
        # Tagged: the first block must be exactly one JSON object.
        try:
            obj = json.loads(blocks[0].strip())
        except json.JSONDecodeError:
            return None
        n_calls = len(blocks)
    else:
        # Untagged: take the first top-level JSON object in the text.
        objs = _decode_all(text)
        if not objs:
            return None
        obj = objs[0]
        n_calls = len(objs)

    call = _normalize(obj)
    if call is None:
        return None
    call["n_calls"] = n_calls
    return call