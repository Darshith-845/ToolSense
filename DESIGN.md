# ToolSense — Design (written before running anything)

## 1. Question
When a small model picks a tool, how much does it rely on the tool's name versus its description, and does that change on tools it has never seen?

## 2. Data
- Dataset: xLAM function-calling 60k
- Which examples I keep, and why:
  - Exactly 1 correct call (why? scoring is simpler and failures are clearer)
  - At least 2 candidate tools (why? with 1 tool there's no choice to make)
- How many test examples: 500 (why this number?) , because it is large enough for precise numbers or somewhat close numbers and small enough to be cheap

## 3. Split
- I split by TOOL, not by example. Why: because if we split by the example, then there might come an tool which is present in the training and as well as in the test, in such cases then there is a possibility where the models have just learned or memorised something about the tool and given out the current answer from memory and not from actual learning, by spliting it by tool we can make sure that model is not just answering by memory
- Held-out tools: ~20% of tools. Any example whose correct tool is held out → test only.
  Examples where a held-out tool appears only as a distractor are dropped
- Also: no held-out tool may appear in training, not even as a distractor. Why: A held-out tool never appears in training, not even as a distractor, because the model would still have read its name and description.
- How I'll check there's no leakage: Basically we make script that sees the tools in the training and the tools in the test and sees that there is nothing common in those lists 

## 4. Test versions (all four)
- Original: unchanged
- Renamed: every candidate tool gets a meaningless name (fn_a7); descriptions and parameters unchanged
- No descriptions shows whether the model can pick correctly from names alone
- Shuffled: names swapped among candidate tools; descriptions stay where they are
- What each one isolates: The original one helps us understand what the baseline is and how it acts, the renamed one helps us understand whether the name matters at all, or just description will do fine, and shuffled one helps us understand which is given more importance the name or the description. When a small model picks a tool, how much does it rely on the tool's name versus its description, and does that change on the tools it has never seen.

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
  dropped 7,034 / test 500. Chance baseline on test: 30.3%.
- No-descriptions also strips parameter descriptions; parameter names and types remain.
- Shuffled: parameters travel with the description, so "followed description" means
  description + parameters.
- Limitation: in renamed, parameter names (e.g. `ip`) still hint at the tool.