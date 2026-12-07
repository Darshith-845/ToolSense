"""Run one model on one test variant.

  python3.11 -m eval.run --model qwen --variant original --limit 20 [--latency]

Writes results/{model}_{variant}.jsonl (or ..._latency.jsonl) one row at a time and resumes from it,
then writes the matching ..._summary.json. Scoring rules: DESIGN.md sec 6, parser rules: sec 9.
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import time
from pathlib import Path

from eval.parse import parse_call

SYSTEM_PROMPT = "You are a helpful assistant with access to tools. Use them to answer the user's request."
QWEN_ID = "Qwen/Qwen2.5-1.5B-Instruct"
GEMINI_ID = "gemini-2.5-flash"
MAX_NEW_TOKENS = 256
WARMUP = 5
GEMINI_RPM = 60  # throttle; 429s are still retried with backoff
VARIANTS = ["original", "renamed", "no_tool_desc", "no_any_desc", "shuffled"]
RESULTS = Path("results")

# ---------- tool schemas (identical for both models) ----------

_SCALAR = {"str": "string", "int": "integer", "float": "number", "bool": "boolean",
           "dict": "object", "callable": "string"}


def _json_type(t: str) -> dict:
    """xLAM's Python-style type string ('List[int]', 'str, optional') -> JSON Schema type."""
    t = t.replace(", optional", "").strip()
    m = re.fullmatch(r"(?i)(list|set|tuple)(?:\[(.*)\])?", t)
    if m:
        inner = m.group(2)
        # Tuple[float, float] / Union[...] -> first member; good enough for a type hint
        if inner and m.group(1).lower() != "tuple":
            return {"type": "array", "items": _json_type(inner)}
        if inner:
            return {"type": "array", "items": _json_type(inner.split(",")[0])}
        return {"type": "array"}
    u = re.fullmatch(r"Union\[(.*)\]", t)
    if u:
        members = {_json_type(x)["type"] for x in u.group(1).split(",")}
        return {"type": "number"} if members <= {"integer", "number"} else {"type": "string"}
    head = re.split(r"[\[,]", t)[0].strip().lower()
    return {"type": _SCALAR.get(head, "string")}


def to_schema(tool: dict) -> dict:
    """xLAM tool -> {"name", "description"?, "parameters": JSON Schema}. Keys absent in the variant stay absent."""
    props, required = {}, []
    for pname, p in (tool.get("parameters") or {}).items():
        prop = _json_type(p.get("type", "str"))
        if "description" in p:
            prop["description"] = p["description"]
        if "default" in p:
            prop["default"] = p["default"]
        elif "optional" not in p.get("type", ""):
            required.append(pname)
        props[pname] = prop
    out = {"name": tool["name"]}
    if "description" in tool:
        out["description"] = tool["description"]
    out["parameters"] = {"type": "object", "properties": props, "required": required}
    return out


# ---------- scoring ----------

def score(ex: dict, parsed: dict | None, variant: str) -> dict:
    name_map, answer = ex["name_map"], ex["answer"]
    picked = parsed["name"] if parsed else None
    tool_correct = parsed is not None and name_map.get(picked) == answer["name"]
    flags = {
        "parse_fail": parsed is None,
        "invented_tool": parsed is not None and picked not in name_map,
        "tool_correct": tool_correct,
        # Python ==: 1 == 1.0, but "1" != 1; omitted default args count as a mismatch
        "exact_match": tool_correct and parsed["arguments"] == answer["arguments"],
    }
    if variant == "shuffled":
        flags["followed_name"] = picked == answer["name"]  # the shown name, which now sits on another tool
        flags["followed_description"] = tool_correct
        flags["neither"] = not (flags["followed_name"] or flags["followed_description"])
    return flags


def summarize(rows: list[dict], exs: list[dict], variant: str, latency_mode: bool) -> dict:
    n = len(rows)
    mean = lambda k, rs=rows: sum(r[k] for r in rs) / len(rs) if rs else None
    parsed = [r for r in rows if not r["parse_fail"]]
    lat_rows = [r for r in rows if not r.get("warmup")]
    lats = sorted(r["latency_s"] for r in lat_rows)
    q = statistics.quantiles(lats, n=10, method="inclusive") if len(lats) >= 2 else [None] * 9
    s = {
        "n": n,
        "tool_accuracy": mean("tool_correct"),  # parse failures count as wrong
        "tool_accuracy_parsed_only": mean("tool_correct", parsed),
        "exact_match": mean("exact_match"),
        "parse_fail_rate": mean("parse_fail"),
        "invented_tool_rate": mean("invented_tool"),
        "latency_mode": latency_mode,
        "latency_n": len(lats),
        "latency_p50_s": statistics.median(lats) if lats else None,
        "latency_p90_s": q[8],
        "batch_sizes": sorted({r["batch_size"] for r in rows}),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "multi_call_rate": sum(r["n_calls"] > 1 for r in rows) / n if n else None,
        "chance_baseline": sum(1 / len(e["tools"]) for e in exs) / len(exs),
    }
    if variant == "shuffled":
        for k in ("followed_name", "followed_description", "neither"):
            s[k + "_rate"] = mean(k)
    return s


# ---------- models ----------

class Qwen:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(QWEN_ID, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(QWEN_ID, dtype=dtype).to(self.device).eval()
        self.stop_ids = {self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}

    def generate(self, exs: list[dict]) -> list[dict]:
        prompts = [self.tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": ex["query"]}],
            tools=[{"type": "function", "function": to_schema(t)} for t in ex["tools"]],
            add_generation_prompt=True, tokenize=False) for ex in exs]
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        with self.torch.no_grad():
            # pure greedy: override generation_config's sampling params and repetition_penalty
            out = self.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                      temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                      pad_token_id=self.tok.pad_token_id)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        per_ex = (time.perf_counter() - t0) / len(exs)
        res = []
        for i in range(len(exs)):
            new = out[i, enc.input_ids.shape[1]:].tolist()
            cut = next((j + 1 for j, t in enumerate(new) if t in self.stop_ids), len(new))
            res.append({"raw_output": self.tok.decode(new[:cut], skip_special_tokens=False),
                        "latency_s": per_ex,
                        "input_tokens": int(enc.attention_mask[i].sum()),
                        "output_tokens": cut})
        return res


class Gemini:
    def __init__(self):
        from google import genai
        from google.genai import errors, types
        self.client, self.types, self.errors = genai.Client(), types, errors
        self.cache = RESULTS / "cache" / "gemini"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.last_call = 0.0

    def _call(self, ex: dict) -> dict:
        t = self.types
        decls = [t.FunctionDeclaration(name=s["name"], description=s.get("description"),
                                       parameters_json_schema=s["parameters"])
                 for s in map(to_schema, ex["tools"])]
        config = t.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0,
                                         tools=[t.Tool(function_declarations=decls)])
        for attempt in range(8):
            time.sleep(max(0.0, self.last_call + 60 / GEMINI_RPM - time.monotonic()))
            self.last_call = time.monotonic()
            t0 = time.perf_counter()
            try:
                resp = self.client.models.generate_content(model=GEMINI_ID, contents=ex["query"], config=config)
            except (self.errors.ClientError, self.errors.ServerError) as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == 7:
                    raise
                time.sleep(min(2 ** attempt * 2, 120))
                continue
            return {"latency_s": time.perf_counter() - t0, "response": resp.model_dump(mode="json", exclude_none=True)}

    def generate(self, exs: list[dict]) -> list[dict]:
        res = []
        for ex in exs:
            key = hashlib.sha256(json.dumps([GEMINI_ID, SYSTEM_PROMPT, ex["query"], ex["tools"]],
                                            sort_keys=True).encode()).hexdigest()
            path = self.cache / f"{key}.json"
            if path.exists():
                hit = json.loads(path.read_text())
            else:
                hit = self._call(ex)
                path.write_text(json.dumps(hit))
            resp = hit["response"]
            # Render the native response as text so the same parser scores both models
            parts = ((resp.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            raw = "".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
            raw += "".join("<tool_call>" + json.dumps({"name": p["function_call"].get("name"),
                                                       "arguments": p["function_call"].get("args", {})})
                           + "</tool_call>" for p in parts if "function_call" in p)
            u = resp.get("usage_metadata") or {}
            res.append({"raw_output": raw, "latency_s": hit["latency_s"],
                        "input_tokens": u.get("prompt_token_count", 0),
                        "output_tokens": u.get("candidates_token_count", 0) + u.get("thoughts_token_count", 0),
                        "thinking_tokens": u.get("thoughts_token_count", 0)})
        return res


# ---------- driver ----------

def load_done(path: Path) -> dict:
    """Rows already written, by id. A half-written last line (killed mid-write) is dropped."""
    if not path.exists():
        return {}
    good = []
    for line in path.read_text().splitlines():
        try:
            good.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    path.write_text("".join(json.dumps(r) + "\n" for r in good))
    return {r["id"]: r for r in good}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "gemini"], required=True)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--latency", action="store_true", help="batch size 1, first 5 rows are warm-up")
    ap.add_argument("--batch-size", type=int, default=8, help="Qwen accuracy runs only")
    args = ap.parse_args()

    exs = [json.loads(line) for line in open(f"data/test_{args.variant}.jsonl")][:args.limit]
    stem = f"{args.model}_{args.variant}" + ("_latency" if args.latency else "")
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"{stem}.jsonl"
    done = load_done(out_path)
    todo = [ex for ex in exs if ex["id"] not in done]
    bs = 1 if args.latency or args.model == "gemini" else args.batch_size
    print(f"{stem}: {len(exs)} examples, {len(exs) - len(todo)} already done, batch size {bs}", flush=True)

    if todo:
        model = Qwen() if args.model == "qwen" else Gemini()
        with open(out_path, "a") as f:
            for i in range(0, len(todo), bs):
                batch = todo[i:i + bs]
                for ex, gen in zip(batch, model.generate(batch)):
                    parsed = parse_call(gen["raw_output"])
                    row = {"id": ex["id"], **gen,
                           "parsed": {"name": parsed["name"], "arguments": parsed["arguments"]} if parsed else None,
                           "n_calls": parsed["n_calls"] if parsed else 0,
                           **score(ex, parsed, args.variant),
                           "batch_size": bs,
                           "warmup": args.latency and len(done) < WARMUP}
                    done[ex["id"]] = row
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                print(f"  {len(done)}/{len(exs)}", flush=True)

    rows = [done[ex["id"]] for ex in exs]
    summary = {"model": args.model, "variant": args.variant, **summarize(rows, exs, args.variant, args.latency)}
    (RESULTS / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
