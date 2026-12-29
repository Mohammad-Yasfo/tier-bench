# Study protocol, version 1.0

Written 26 December 2026, after the pilot and before the main run. The code in
this repository is part of the protocol: `main_run.py` holds the plan and
`analyze.py` the analysis. Once tagged, neither changes; anything done
differently is reported as a deviation. No success rate per tier was looked at
in the pilot, and no result is computed before the last window ends.

## Problem

Amazon Bedrock sells the same model ID at several service tiers. Flex costs
half of Standard and is processed after Standard under load. The AWS pages we
read describe the latency trade-off and say nothing about output behaviour.
Prior tier comparisons we found measure latency and cost only.

This applies model equality testing (Gao et al., ICLR 2025) to a new axis, the
service tier, and extends it from single completions to agent episodes. It is
not a new statistical method.

## Questions

- RQ1. Task success: is Flex equivalent to Standard, on average over the models?
- RQ2. Output distribution: can a two-sample test tell the tiers apart on
  fixed prompts?
- RQ3. Behaviour: do tool sequences, arguments, invalid calls and step counts
  differ more between tiers than within one?
- RQ4. Latency, errors and cost per successful task.

## Runs in a block

| Side | What it is | Purpose |
|---|---|---|
| S | Standard | reference |
| F | Flex | the question |
| S2 | Standard again | A/A: how often each test raises a false alarm |
| C | Standard plus "Use at most five tool calls." | positive control: can the tests detect a moderate change? |

## Design

- Models, through the Converse API in us-east-1: DeepSeek V3.2, Qwen3 Coder
  Next, gpt-oss-120b, Kimi K2.5, GLM-5. Claims are limited to these.
- Tasks: the 30 in `hard.py`. The 40 easy ones were used in the pilot only.
- Temperature 1.0 throughout.
- A block is one (model, task, repeat). Its runs start together in random order.
- Eight time windows. Each holds every model and task once, so each is a complete
  repeat. S2 and C ride along in two of the eight, picked at random per model and
  task. 1,200 blocks, 3,000 runs.
- Distribution test: 20 prompts, up to 60 output tokens, 5 samples per prompt,
  group and window. Groups S, F and S2 at temperature 1.0, and C, which is
  Standard at 0.8. 16,000 calls.
- Planned windows: six from 26 to 29 December, two on 4 and 5 January 2027; four
  of the eight in US business hours. The last week of December is a holiday
  period, so load is probably lower than usual. The actual times are in the data.
- Load is not visible to us. The ratio of Flex to Standard median call time in
  each window is the declared proxy.
- Spend stops at $36.90, which with the $2.53 pilot stays under $40. Each window
  may bring the total to its share, (w+1)/8, so no window starves a later one.
  Blocks not run are reported as missing.

## Analysis

- RQ1, the only confirmatory claim on success: Flex minus Standard, averaged over
  the five models, equivalent if the 90% interval lies within 5 points (two
  one-sided tests at 5%). The interval resamples tasks.
- Per model: interval and smallest margin that would pass. No claim is made. By
  simulation all five would rarely pass even if the tiers were identical.
- Power, by simulation with within-cell variance near 0.17: about 0.80 if the
  tiers are identical, 0.55 if Flex loses 2 points, and a 6% chance of a false
  pass at a true loss of 5 points. The variance comes from a model fitted to the
  pilot, because the pilot had no repeats.
- RQ2: squared maximum mean discrepancy with a Hamming kernel on 200 characters,
  per model, 999 permutations inside prompt and window. A model's tiers are
  called different at Holm-adjusted p of 0.05 or less.
- RQ3, main test: tool calls per run, Flex minus Standard inside blocks, sign-flip
  test at 5%, all models together. Sequence and exact-call similarity, the
  per-model versions, tool errors, step limits and calls written as text are
  descriptive.
- RQ4: call time, failed calls and cost per solved task, per side, descriptive.
- Windows: the RQ1 difference and the load proxy per window, descriptive.

## Reading the controls

- Control missed: success, if the 90% interval of C minus S includes zero; tool
  calls, if p is above 0.05; distribution, per model, if adjusted p is above 0.05.
  A tier result of "no difference" on that test is then reported as uninformative.
- A/A alarm: if S2 against S is flagged on a test, a tier difference on that test
  is not interpreted.
- The controls are moderate changes, chosen so that this sample size can see them.
  They do not show that a smaller change would be seen.

## Margin

Five points is a judgement: about one more failed task in 20, set against half the
token price. The smallest passing margin is reported so readers can use their own.

## Failures

Whole blocks are left out, never one side. RQ1 is computed three ways: both runs
completed and every call served on the tier asked for; both runs completed; and
failures counted as failed tasks. Equivalence is claimed only if all three agree.
A block that loses this laptop's own connection is run again as a whole. A read
timeout counts as a service failure, because it may be the tier being slow.

## What this study cannot show

- That both tiers run the same weights, precision or hardware. Load alone can
  change temperature 0 output.
- Anything about heavy load, other Regions, other models or later dates.
- Anything about long tasks or real tools.
- That switching is safe. Latency tails and availability are separate.

## Changes

0.1 to 0.2, before data: per-model claim replaces the pooled one; A/A and
positive-control arms added; distribution test specified and made co-primary;
invalid calls and steps added; temperature 0 separated; six windows instead of
three; block-level exclusion with three analyses; the 19 upstream tasks
dropped as a data source; the 0.83 power figure withdrawn, because it assumed
independent runs at 75% success. Power is recomputed from pilot variance.

Pilot, 26 December 2026, about $2.53 by list price. Easy set: 400 runs planned,
Standard and Flex. Hard set: 109 completed runs, Standard only, stopped by its
limit. No success rate was computed per tier.

- The easy set was too easy: 28 of 40 tasks were solved every time at the last
  look, with 392 runs done. The hard set was written in response: 83 of 109
  solved, 53 to 94% by model.
- Unfair items fixed: the prompt now gives today's date; one task now states the
  date format it checks; setting a stock level to its current value no longer
  counts as a change (4 runs rescored). A tied answer and an unclear discount
  date were fixed before any model saw them.
- Step limit raised from 10 to 25, because orders come 8 to a page.
- The spend record missed runs cut off by the limit; it now logs every call.
- Hard runs cost about five times as much as easy ones. At $40 in total the
  design cannot show equivalence within 5 points for each model.

0.2 to 1.0, after the pilot and a second independent review, before the main run:
success is claimed only for the average over models at 5 points, because the budget
cannot support a claim per model; the temperature 0 part was dropped to pay for
eight repeats instead of six; the controls were made stronger, because simulation
showed the first ones would probably be missed; a named test on tool calls; fixed
rules for the controls; the mixed model was dropped. The review recomputed all 30
answers separately and found no mismatch. The pilot lost one pair of 200 to an
unrecorded crash; any crash is now reported.

## Deviations after the lock

1. 26 December 2026, after window 0. Two of its 150 blocks crashed and were not
   recorded: `deepseek.v3.2|h-14` (sides C, S, S2, F) and `zai.glm-5|h-21` (F, S).
   Some client errors (read timeout, closed connection) carry an empty response
   field that the code did not handle. Which error it was, and on which side, is
   unknown. The code now records these errors and retries them as planned. The two
   blocks were run again the same day. No success rate or tier comparison had been
   looked at. The code fingerprint in the data differs from here on.

## Notes that are not deviations

- 28 December 2026, window 3. One run (`zai.glm-5|h-26`) ended in a
  ValidationException. The model had called a tool that does not exist, with a
  stray `</arg_value>` in the name, and the service refused the next request
  because that name is not a valid tool name. The error is in the data as a
  service error although the model caused it. It was not run again, and the rules
  under "Failures" apply unchanged. Its tier was not looked at.
- 29 December 2026, before the last two windows. `power.py` was added because the
  simulation behind the power figures had not been saved. On the final pilot
  scores it gives 0.85 to 0.88 if the tiers are identical, 0.56 to 0.61 at a
  2-point loss and 0.05 to 0.06 at a 5-point loss. On the scores as first
  recorded, before four runs were rescored, it gives 0.80 to 0.86, 0.53 to 0.58
  and 0.05 to 0.06, close to the figures above. The pilot ran 15 of the tasks at
  temperature 1.0 and the other 15 at temperature 0; fitted to the temperature
  1.0 runs alone, and assuming the other tasks behave alike, it gives 0.85 to
  0.91, 0.56 to 0.63 and 0.04 to 0.05. The plan does not change.
- 29 December 2026. "Prior tier comparisons we found measure latency and cost
  only" is not right. A vendor blog post of 5 November 2026 (Opper, "Batch API vs
  Flex vs Standard") compared the category given to 100 support tickets on
  several tiers. InferOps ("LLM Cost-Optimisation Benchmark v1", May 2026) scored
  batch against synchronous calls. Neither sets a margin or tests
  agents. The paper cites both.
