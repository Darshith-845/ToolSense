# ToolSense — Design (written before running anything)

## 1. Question
When a small model picks a tool, how much does it rely on the tool's name versus its description, and does that change on tools it has never seen?

## 2. Data
- Dataset: xLAM function-calling 60k
- Which examples I keep, and why:
  - Exactly 1 correct call (why? scoring is simpler and failures are clearer)
  - At least 2 candidate tools (why? with 1 tool there's no choice to make)
- How many test examples: Qwen n=, Gemini n= (set from pilot; see sec 10).
  Why: a paired comparison's 95% CI half-width ≈ 1.96 × √(flip rate) / √n.
  With n=500 and ~15% of examples flipping between variants, that is ±3.4 pts,
  too wide to detect my predicted 3–5 pt drops. Final n is set from the flip
  rate measured in a 100-example pilot, targeting detection of drops ≥ 3   pts.
  Cost is not the constraint: Qwen is free on Colab, and Gemini at this
  scale is a few dollars.
## 3. Split
- I split by TOOL, not by example. Why: because if we split by the example, then there might come an tool which is present in the training and as well as in the test, in such cases then there is a possibility where the models have just learned or memorised something about the tool and given out the current answer from memory and not from actual learning, by spliting it by tool we can make sure that model is not just answering by memory
- Held-out tools: ~20% of tools. Any example whose correct tool is held out → test only.
  Examples where a held-out tool appears only as a distractor are dropped
- Also: no held-out tool may appear in training, not even as a distractor. Why: A held-out tool never appears in training, not even as a distractor, because the model would still have read its name and description.
- How I'll check there's no leakage: an assert in the split script checks that
  the set of all tool names in train (correct tools AND distractors) has no
  overlap with the set of all tool names in test. The assert passes.
- Caveat: this only guarantees the tools are unseen by a model I fine-tune.
  Qwen and Gemini may have seen xLAM during pretraining, so "unseen tools"
  is only truly tested in step 4 (my LoRA models).
## 4. Test versions (all five)
- Original: unchanged
- Renamed: every candidate tool gets a meaningless name (fn_a7); descriptions and parameters unchanged
- No tool description: real names; tool description removed; parameter
  descriptions, names and types kept. Isolates: the tool description.
- No descriptions at all: real names; tool AND parameter descriptions removed;
  parameter names and types kept. Compared with "no tool description",
  isolates the parameter descriptions.
- Shuffled: names swapped among candidate tools; descriptions stay where they are
- What each one isolates: The original one helps us understand what the baseline is and how it acts, the renamed one helps us understand whether the name matters at all, or just description will do fine, and shuffled one helps us understand which is given more importance the name or the description. 

## 5. Models
- Small open model: Qwen2.5-1.5B-Instruct (why: supports tool calling, runs on a free GPU)
- API model: Gemini Flash (why: what a developer would use today)
- Same system prompt and identical tool schemas for both models. The formats differ, which I note as a limitation

## 6. Metrics
- Tool-selection accuracy (main metric)
- Exact-match on the full call
- Parse-failure rate (why track this separately? ) Basically we want to know whether the model is misunderstanding the tools or is it just tools are formatted resulting in bad performance and thats why we need parse failure rate
- p50 latency, cost per correct call
- Shuffled only: % that followed the NAME vs % that followed the DESCRIPTION
- 95% confidence intervals with paired bootstrap, 1,000 resamples
- Chance baseline: 1 ÷ number of candidate tools, averaged across test examples

### Measurement parity (how Qwen and Gemini are compared fairly)
- Accuracy: headline tool accuracy counts parse failures as wrong
  (denominator = all examples). Secondary: tool accuracy on parsed examples
  only, plus parse-fail rate reported separately. Gemini's native function
  calling returns structured output and almost never fails to parse;
  Qwen's raw text can, so the gap in formatting is reported, not hidden.
- Latency: wall-clock seconds per example, from sending the request to
  receiving the call. Batch size 1, examples run one at a time, first 5
  dropped as warm-up. Report p50 and p90.
  - Qwen: one Colab T4 GPU, fp16, greedy, max_new_tokens=256. Latency
    measured on a random 200-example subset; accuracy runs may be batched
    (greedy output does not depend on batch size).
  - Gemini: called from the same Colab runtime, network time included,
    because that is what a developer actually experiences.
- Cost per correct call = total cost ÷ number of correct tool calls.
  - Gemini: input + output tokens (from the API's usage metadata) × the
    published price per token, with the price and the date I checked it.
  - Qwen: wall-clock GPU time × on-demand hourly price of a T4 from a named
    cloud provider (price + date noted). Colab is free, but "free" isn't a
    cost a developer could plan around, so I price the hardware.
- Limitation: local GPU vs hosted API is not identical hardware; the point
  is to compare what a developer would pay and wait for with each option.

## 7. Predictions (written before running anything)

My view: small models lean on tool names as a shortcut; large models read descriptions.
- Qwen original accuracy: 70%
  Reason: most xLAM queries clearly match one tool, but a 1.5B model will slip on
  arguments and formatting. Chance level is ~25–33% (3–4 candidate tools).
- Qwen renamed drop: 12 points (→ ~58%)
  Reason: without meaningful names Qwen loses its main shortcut, but descriptions
  are still clear enough to rescue many cases.
- Qwen no-descriptions drop: 5 points (→ ~65%)
  Reason: if Qwen relies on names, removing descriptions should hurt less than
  removing names.
- Gemini renamed drop: 3 points
  Reason: large models read descriptions well, so names matter less.
- On shuffled, Qwen follows the NAME 60% of the time (description ~30%, neither ~10%)
  Reason: when name and description conflict, a name-reliant model should usually
  follow the name.
- What would surprise me most: Qwen following the DESCRIPTION on shuffled more often
  than the name, because that would mean small models read descriptions after all,
  against the PA-Tool paper's premise.

## 8. What would prove me wrong
"Small models rely on names" is wrong if Qwen's renamed drop is close to 0 (its confidence interval includes 0) and on shuffled Qwen follows the description more often than the name. Mixed case: a small renamed drop but name-following on shuffled would mean names only win when they conflict with descriptions.

## 9. Decisions made during build (after predictions, before any model runs)
- Dropped 140 examples where two candidates share a name (ambiguous scoring). 20,298 kept.
- Split by tool NAME. 678/3,388 names held out. Train 8,535 / test pool 4,729 /
  dropped 7,034 / test 500. Chance baseline on test: 30.3%. (superseded, see sec 10)
- No-descriptions also strips parameter descriptions; parameter names and types remain.
- Shuffled: parameters travel with the description, so "followed description" means
  description + parameters.
- Limitation: in renamed, parameter names (e.g. `ip`) still hint at the tool.
- Parser rules (revised before pilot; affect scores):
  - Tagged output: only the FIRST <tool_call> block is scored. Its content
    (whitespace stripped) must be exactly one JSON object, else parse failure.
    So: broken first block → failure even if a later block is valid; prose
    inside the tags → failure; two JSON objects in one block → failure.
    Text outside the tags is ignored when tags exist.
  - Untagged output: decode top-level JSON objects left to right, stopping at
    the first broken one; the first object is scored. A stray "{" in prose
    before the JSON → failure.
  - No repair: never extract a nested object from broken JSON.
  - "parameters" accepted as "arguments"; missing arguments → {}; arguments as
    a JSON string are decoded; invalid string or null → failure.
  - n_calls = calls attempted (number of blocks; untagged: number of JSON
    objects decoded before the first broken one, call or not). Diagnostic only.
  - Reason for revision: the first version could pull a nested object out of
    broken JSON (a repair), and scored the first *valid* call instead of the
    first call. Found by code review before any pilot run; re-parsing the
    20 smoke-test outputs changed nothing.
## 10. Revisions after review (2026-12-07, before any model runs)
- Test size: target = detect a drop of ≥ 3 pts with 80% power (3 is the smallest
  effect I predicted). n = 7.84 × flip rate / 0.03², flip rate from a 100-example
  pilot (original vs renamed). Qwen n = __, Gemini n = __ (filled after pilot).
- Variants: no_descriptions split into no_tool_desc and no_any_desc.
  The sec 7 "no-descriptions drop 5 pts" prediction maps to no_any_desc (unchanged).
  New prediction: no_tool_desc drop 2 pts (< 5). Reason: parameter descriptions
  still explain the tool, so removing only the tool description should hurt less.
  Note: 2 pts is below my 3-pt detection target, so I expect this drop's CI to
  include 0; a clearly detectable drop (≥ 3 pts) would mean Qwen uses the tool
  description more than I think.
- Clarify: sec 7's 70% is a tool-accuracy prediction. Exact-match prediction: 50%.
  Reason: I expect roughly 70% of correct-tool calls to also have exactly right
  arguments (70% × ~0.7 ≈ 50%).
- Falsification criterion replaced (original kept in sec 8): "Small models rely on
  names" is wrong if Qwen's renamed-drop CI lies entirely below 3 pts, OR if on
  shuffled Qwen follows the description more often than the name with the CI on
  the difference excluding 0. Reason: the original treated "no drop detected" as
  "no drop", which is too easy to reach with a small n.
- Gemini 3-pt prediction: kept; Gemini n is sized from its pilot to detect 3 pts.
- Contamination: models may have seen xLAM; "unseen tools" is only tested in step 4.
- Measurement parity: added to sec 6.