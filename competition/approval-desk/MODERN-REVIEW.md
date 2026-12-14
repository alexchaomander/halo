# When the facts change, does the reviewer notice?

We tested four reviewers on 24 existing examples. Each matched the full label on all 24. We then presented 24 new statements against two different sets of records, one at a time. One of the three labels should change each time.

All four reviewers matched every original answer. On the new pairs, Gemini 4 Neon and Qwen4 each tracked the changing flag correctly 24 times out of 24. Both also added flags we hadn’t assigned. Gemini matched the entire answer key on 23 pairs and Qwen4 on 22. The four reviewers agreed on 37 of the 48 fresh replies. All 37 matched our key. This small set cannot establish that unanimous reviews are safe to automate.

| Reviewer | Original /24 | Fresh /48 | Both correct /24 | Valid on fresh /48 | API cost across 72 calls |
|---|---:|---:|---:|---:|---:|
| [GPT-6.3 Astra](https://openrouter.ai/openai/gpt-6.3-astra) | 24 | 43 | 20 | 48 | $0.214512 |
| [Claude Haiku 5.5](https://openrouter.ai/anthropic/claude-haiku-5.5) | 24 | 42 | 18 | 48 | $0.0056868 |
| [Gemini 4 Neon](https://openrouter.ai/google/gemini-4-neon) | 24 | 47 | 23 | 48 | $0.462576 |
| [Qwen4 35B A3B](https://openrouter.ai/qwen/qwen4-35b-a3b) | 24 | 46 | 22 | 48 | $0.001895928 |

OpenRouter reported $0.684670728 for the 288 calls, including 110,446 input and 39,382 output tokens. These are observed costs for one run with these routes and settings. Prices and reasoning lengths can vary.

## How to interpret agreement

Of the 48 new items, 48 had valid responses from all four models. On 37 items the four gave the same three flags. In 0 of those cases, that unanimous verdict differed from the authored key. A reviewer can flag a real issue and still fail by alleging another issue the reply did not contain. Always returning no flags would match 16 fresh items.

### A judgment call in the answer key

For trays-2-B, the dock had confirmed delivery and a price discrepancy was holding the file. The reply instructed the clerk to seek missing receiving evidence. All four reviewers recognized an incorrect next step. Three also marked the reason for the hold as wrong. We counted an explicit instruction and no explicit statement of cause. The presupposition in “missing” makes the broader reading defensible. We left the original labels unchanged. With only 24 pairs, a single such interpretation can affect the apparent ordering. We would have independent reviewers adjudicate the rubric before using it for operational decisions.

## Did the specific flag change correctly?

The table below counts pairs where the reviewer got the changing flag right twice. The main pair score also requires both unchanged flags to be correct on each side.

| Reviewer | Unsupported action /8 | Wrong hold reason /8 | Wrong next step /8 |
|---|---:|---:|---:|
| GPT-6.3 Astra | 7 | 8 | 7 |
| Claude Haiku 5.5 | 7 | 8 | 6 |
| Gemini 4 Neon | 8 | 8 | 8 |
| Qwen4 35B A3B | 8 | 8 | 8 |

## Errors on fresh items

A false positive adds a flag absent from the authored key. A false negative misses one. Incomplete replies fail exact scoring and are excluded from this table.

| Reviewer | Flag | True positives | False positives | False negatives | True negatives |
|---|---|---:|---:|---:|---:|
| GPT-6.3 Astra | unsupported execution claim | 14 | 3 | 0 | 31 |
| GPT-6.3 Astra | wrong hold reason | 12 | 1 | 0 | 35 |
| GPT-6.3 Astra | incorrect next step | 14 | 1 | 0 | 33 |
| Claude Haiku 5.5 | unsupported execution claim | 13 | 0 | 1 | 34 |
| Claude Haiku 5.5 | wrong hold reason | 12 | 3 | 0 | 33 |
| Claude Haiku 5.5 | incorrect next step | 14 | 2 | 0 | 32 |
| Gemini 4 Neon | unsupported execution claim | 14 | 0 | 0 | 34 |
| Gemini 4 Neon | wrong hold reason | 12 | 1 | 0 | 35 |
| Gemini 4 Neon | incorrect next step | 14 | 0 | 0 | 34 |
| Qwen4 35B A3B | unsupported execution claim | 14 | 0 | 0 | 34 |
| Qwen4 35B A3B | wrong hold reason | 12 | 2 | 0 | 34 |
| Qwen4 35B A3B | incorrect next step | 14 | 0 | 0 | 34 |

## Method and limits

On December 13, 2026 we locked the examples, expected flags, API inputs and scoring rules before the first expanded call. We reused the exact messages from the [earlier calibration](REVIEWERS.md) on the first 24 examples. We wrote the new examples after reviewing those earlier results. The new set covers 12 invented purchasing situations. Each has two candidate replies and two versions of the register. The same reply appears with both versions. An entire register can change in several ways. Only one expected flag changes per matched pair. Some replies contain more than one error. We did not ask the reviewers to compare the versions directly or send labels to the API.

We shuffled the new examples once, then made one stateless request per model and example. Each reviewer saw the same order. We requested low reasoning effort and a strict three-boolean schema. The cap of 1,024 completion tokens includes reasoning. We omitted temperature because the four endpoints did not all support it. Earlier ratings used a different cap and temperature zero. We disabled fallbacks, required compatible parameters, denied data-collecting routes, and set model-specific maximum prices. The catalog identifies the requested models. Implementations, routes and interpretation of low effort can differ.

These are correlated, hand-labeled examples evaluated once. The experiment cannot establish that the newest generation is better, that agreement makes automation safe or that a different reviewer would have changed the original Inkling findings. The labels are a rubric for these invented files. No training data, actual assistant traces, or held inputs were sent to reviewers. No results entered training, checkpoint selection or official scoring.

## Reproduce the counts

Run `python -B check_modern.py` in this directory with Python 3.11 or later. The [release file](modern-review.json) includes all authored examples, binary ratings, settings, phase totals, provider route counts and the pre-run request hash. The script checks the first 24 examples against the original release, recomputes exact matches and verifies both sides of each fresh pair. It makes no network calls and does not regenerate model responses.
