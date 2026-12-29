# ToolSense

When a small model picks a tool, is it reading the description or just going by the name? And does that hold for tools it has never seen?

I'm testing this on xLAM-60k with Qwen2.5-1.5B and Gemini Flash.

**Status:** in progress. So far I've only done a 20-example run of Qwen on the original tools, to check the code works. The real runs haven't started, so there are no results yet.

## How it works

Every test example has one correct call and at least two tools to choose from. Each one is run in five versions:

| Version | What changes |
|---|---|
| original | nothing |
| renamed | tool names become meaningless, like `fn_a7` |
| no_tool_desc | tool descriptions removed |
| no_any_desc | tool and parameter descriptions removed |
| shuffled | names swapped between tools, descriptions stay put |

If accuracy drops a lot on `renamed`, the model was leaning on names. `shuffled` shows which one it follows when the name and description disagree.

The data is split by tool, not by example. Held-out tools never show up in training, not even as wrong options, and the split script fails if one does.

I wrote my predictions down before running any model. They're in [DESIGN.md](DESIGN.md), along with the scoring rules and what would prove me wrong.

## Running it

```bash
pip install torch transformers huggingface_hub pyyaml numpy scipy google-genai
python data/split.py      # download, filter and split the data
python data/perturb.py    # build the five versions

python -m eval.run --model qwen --variant original --limit 20
python -m eval.run --model qwen --variant renamed --limit 20
python -m eval.compare --model qwen original renamed
```

You may need to accept the xLAM-60k terms on Hugging Face and log in first. Gemini runs need `GEMINI_API_KEY`. The exact versions I use are in `pyproject.toml`.
