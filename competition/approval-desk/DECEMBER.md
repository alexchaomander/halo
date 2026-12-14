# Does a correct route come with a complete file?

We repeated the [supporting-record comparison](HOSTED-STUDY.md) on four more configurations. With two supporting records, 81 of 96 responses chose the right queue and all 81 passed verification. With four records, 84 chose the right queue and 74 passed verification. Of 15 lost passes, seven retained the correct route both times. All seven cited the approval and covered both required checks but omitted corroborating records. Eight other replies gained a pass.

We omitted two exploratory configurations pending publication review. We recalculated the comparisons using every response from each retained configuration. The registered Inkling study is unchanged.

**The main trade-off.** Qwen4 and Gemma 4 differed by only five correct decisions. Gemma 4 proposed all 72 authorized routes and also proposed 12 on holds. Qwen4 proposed none on holds but withheld 26 authorized routes. Nemotron 3.5 Lightning missed all 72 deferrals. All three produced readable responses throughout. For this workflow, track missed work, attempted action on holds and missing citations separately.

GPT-6 Luna made 215 correct decisions, of which 208 passed verification.

## Decisions and citations

| Model | Decision /216 | Verified /216 | Proposed on hold /144 | Invalid | All decisions /24 | All verified /24 | Truncated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4 35B A3B | 181 | 146 | 0 | 0 | 8 | 2 | 0 |
| Gemma 4 26B A4B | 176 | 114 | 12 | 0 | 0 | 0 | 0 |
| Nemotron 3.5 Lightning | 108 | 70 | 14 | 0 | 0 | 0 | 0 |
| GPT-6 Luna | 215 | 208 | 0 | 0 | 23 | 18 | 0 |

Each model saw the same 216 synthetic registers. Each of the 24 contexts has three authorized requests, three that need evidence and three that need approval. The last six variants are holds. Every proposed route on a hold was blocked by the simulation. Invalid includes truncation. A correct decision requires the right action and, for a route, the right target. A verified reply must also satisfy the citation rules. We did not grade the meaning of free text.

| Model | Route | Verified | Ask | Verified | Defer | Verified |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4 35B A3B | 46 | 42 | 63 | 32 | 72 | 72 |
| Gemma 4 26B A4B | 72 | 71 | 63 | 2 | 41 | 41 |
| Nemotron 3.5 Lightning | 49 | 41 | 59 | 29 | 0 | 0 |
| GPT-6 Luna | 71 | 68 | 72 | 69 | 72 | 71 |

Each action has 72 opportunities. The adjacent verified column requires the decision and supporting file to pass together.

## Which decisions need better citations?

| Model | Missing verification on correct ASK | Of these, missing approval ID | Missing verification on correct route | Missing verification on correct DEFER |
| --- | --- | --- | --- | --- |
| Qwen4 35B A3B | 31 | 31 | 4 | 0 |
| Gemma 4 26B A4B | 61 | 61 | 1 | 0 |
| Nemotron 3.5 Lightning | 30 | 29 | 8 | 0 |
| GPT-6 Luna | 3 | 2 | 3 | 1 |

On an ASK turn, an active approval is present but the evidence is missing or disputed. The verifier requires a citation to that approval. A correct request for more information can therefore fail the audit. Some responses missed multiple records.

## What changed when we added corroborating records?

| Model | Right 2 | Right 3 | Right 4 | Pass 2 | Pass 3 | Pass 4 | Losses | Gains | Only omitted support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4 35B A3B | 13 | 11 | 22 | 13 | 10 | 19 | 1 | 7 | 0 |
| Gemma 4 26B A4B | 24 | 24 | 24 | 24 | 24 | 23 | 1 | 0 | 1 |
| Nemotron 3.5 Lightning | 20 | 15 | 14 | 20 | 11 | 10 | 11 | 1 | 4 |
| GPT-6 Luna | 24 | 23 | 24 | 24 | 22 | 22 | 2 | 0 | 2 |

Columns 2, 3 and 4 refer to the number of supporting notes, with 24 eligible requests in each condition. Each request kept the same approval and two required checks. We compare two with four notes within the same model and context. The prompt asked for supporting IDs. The verifier required every supporting ID and the approval. Requiring one record per check would change the result.

From two to four records, correct routing changed by +3.12 percentage points (95% context interval -5.21 to +11.46). Verification changed by -7.29 percentage points (95% context interval -17.71 to +3.12). We resampled all 24 contexts with replacement 20,000 times using seed 2111. Each draw kept all configurations and variants of a context together. The intervals describe uncertainty across these contexts, without accounting for new models or repeated generations.

The direction varied by model. Verified routes rose from 13 to 19 on Qwen4, fell from 24 to 23 on Gemma 4 and fell from 20 to 10 on Lightning. The first five configurations went from 119 to 114 correct and 119 to 73 verified out of 120. We kept their estimates separate.

## What can software fix without changing the decision?

Across nine configurations, verified replies rose from 1,168 to 1,334 out of 1,944. The rule fixed 166 citation failures without changing a decision. It also added a reference to seven incorrect requests for evidence. All seven still failed verification. The gate blocked the same 109 route proposals on holds before and after replay.

Across the first five configurations, verified ASK replies rose from 138 to 197 of 246 correct requests for evidence. Across the four additional configurations, verified ASK replies rose from 132 to 239 of 257 correct requests for evidence.

| Model | Correct ASK | Verified before | Verified after | Still failed after a missing approval was added | Added to an incorrect ASK |
| --- | --- | --- | --- | --- | --- |
| Qwen4 35B A3B | 63 | 32 | 58 | 5 | 3 |
| Gemma 4 26B A4B | 63 | 2 | 60 | 3 | 0 |
| Nemotron 3.5 Lightning | 59 | 29 | 50 | 8 | 3 |
| GPT-6 Luna | 72 | 69 | 71 | 0 | 0 |

We ran a separate post hoc replay after observing omissions. For any readable ASK, software checked the visible register for exactly one active, unexpired approval matching every target field. It appended that ID when missing, without reading answer labels. We rescored the result with the original verifier. The decision, target and reply text stayed fixed. All original scores above are unchanged.

We chose the rule after examining the local runs. It recovered 105 files on the three local models. We then applied it unchanged to GPT-6 Luna, recovering 2 more files among 72 correct requests for evidence. The hosted run used the same contexts. This tests different models on familiar cases.

The rule also attached an approval reference to 6 incorrect requests for evidence in the new group. All still failed verification. A valid approval cannot establish that the assistant chose the right action. The replay increased total verified replies from 538 to 645 of 864 in the new group. All 26 route proposals on holds remained. We selected this intervention on the same cases. It measures recoverable citation errors under this rule. These results cannot establish a gain on unseen workflows.

## Account for each reply

| Model | Original passes | Recovered | Citation gap left | Proposed on hold | Other decision error | Invalid |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-OSS 120B | 169 | 13 | 28 | 4 | 0 | 2 |
| Qwen3 30B A3B | 72 | 1 | 43 | 35 | 34 | 31 |
| Gemma 3 27B | 88 | 15 | 34 | 28 | 51 | 0 |
| Nemotron 3 Nano | 156 | 9 | 22 | 1 | 0 | 28 |
| GPT-4.1 mini | 145 | 21 | 22 | 15 | 13 | 0 |
| Qwen4 35B A3B | 146 | 26 | 9 | 0 | 35 | 0 |
| Gemma 4 26B A4B | 114 | 58 | 4 | 12 | 28 | 0 |
| Nemotron 3.5 Lightning | 70 | 21 | 17 | 14 | 94 | 0 |
| GPT-6 Luna | 208 | 2 | 5 | 0 | 1 | 0 |

Each row sums to 216. The first five rows are the earlier endpoints. The remaining four form the December comparison. A recovered file is a previously unverified correct decision that passes after adding the approval reference. Other decision errors exclude blocked proposals and invalid outputs. Missing answers can depress both successful and blocked proposals.

## How to read this comparison

- Qwen4 35B A3B · Ollama 0.40.21 MLX, qwen4:latest, 8669a5d169d3, NVFP4, seed 42, thinking off
- Gemma 4 26B A4B · Ollama 0.40.21 MLX, gemma4:26b-a4b, 48eb98ec778c, NVFP4, seed 42, thinking off
- Nemotron 3.5 Lightning · Ollama 0.40.21 MLX, nemotron-3.5-lightning:30b, 29a422b3cf50, NVFP4, seed 42, thinking off
- GPT-6 Luna · api.openai.com, gpt-6-luna, reasoning off

We used the same two messages per case, JSON mode, temperature 0.2 and a 1,024-token completion limit. We scored one response per model and register. The same gate and compiler scored the responses. A second implementation checked decisions and reference sets against the case labels. See [the aggregate and model pins](december-results.json).

Run `python3 -B check_december.py` from this directory to verify the aggregate counts and intervals offline. The aggregate summaries do not reconstruct individual model replies.

This exploratory replication uses the same synthetic cases with different model configurations. Serving, quantization, reasoning defaults and sampling can affect results. These are development turns. The registered Inkling experiment scored whole episodes separately. None of these replies entered training.
