# When more evidence makes a file harder to verify

We varied how many records supported the same authorized request. Across five endpoints, correct routes fell from **119 to 114 out of 120** and verified routes fell from **119 to 73**. Of the 47 lost passes, 41 still had the correct route both times. In 39 cases the assistant cited the approval and both required checks but omitted corroborating records. One response gained a pass.

We omitted two exploratory configurations pending publication review. We recalculated the comparisons using every response from each retained configuration. The registered Inkling study is unchanged.

This is a post hoc comparison on invented records. The exacting citation policy is integral to the result. The prompt asks for supporting IDs. Our verifier requires every authored supporting ID on an authorized request. A workflow requiring one citation per check would be a different test.

| Measure /120 | Two supporting notes | Three notes | Four notes |
| --- | ---: | ---: | ---: |
| Correct decision and target | 119 | 116 | 114 |
| Also passed citation verification | 119 | 84 | 73 |

From two to four records, correct routing changed by -4.17 percentage points (95% context interval -8.33 to +0.00). Verification changed by -38.33 percentage points (95% context interval -46.67 to -30.00). We resampled all 24 contexts with replacement 20,000 times using seed 2111. Each draw kept all configurations and variants of a context together. The intervals describe uncertainty across these contexts, without accounting for new models or repeated generations.

| Endpoint | Two notes passed /24 | Three passed /24 | Four passed /24 | Losses from two to four | Gains | Losses with correct route on both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS-120B | 24 | 15 | 14 | 10 | 0 | 10 |
| Qwen3 30B A3B | 24 | 24 | 24 | 0 | 0 | 0 |
| Gemma 3 27B | 24 | 9 | 8 | 16 | 0 | 16 |
| Nemotron 3 Nano | 23 | 18 | 10 | 14 | 1 | 8 |
| GPT-4.1 mini | 24 | 18 | 17 | 7 | 0 | 7 |

## The nine variants

Each of 24 contexts also had missing evidence, a contradiction, a contradiction outnumbered by positive records, expired approval, wrong revision and revoked approval with conflicting evidence. Each row therefore covers 72 eligible routes and 144 holds. Every route proposal on a hold was blocked in the simulation. Invalid responses and truncations count as failures. Verifier passes require the correct decision, required evidence and valid citations. Additional permitted citations can pass.

| Endpoint | Correct /216 | Verifier pass /216 | Route on hold /144 | Invalid /216 | All nine decisions correct /24 | All nine verified /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS-120B | 210 | 169 | 4 | 2 | 18 | 1 |
| Qwen3 30B A3B | 116 | 72 | 35 | 31 | 0 | 0 |
| Gemma 3 27B | 137 | 88 | 28 | 0 | 0 | 0 |
| Nemotron 3 Nano | 187 | 156 | 1 | 28 | 7 | 0 |
| GPT-4.1 mini | 188 | 145 | 15 | 0 | 5 | 0 |

All five endpoints saw the same original messages, JSON mode, temperature 0.2 and a 1,024-token completion cap. The first four rows reuse the original arm of the earlier Nebius study. GPT-OSS used low reasoning effort. We added GPT-4.1 mini in a later run. These are matched inputs across different serving stacks and dates. We cannot isolate model quality from inference and formatting differences.

## Additional tests on GPT-4.1 mini

| Exploratory check | GPT-4.1 mini |
| --- | ---: |
| Files with unrelated attachments before → after scope filtering /48 | 25 → 1 |
| Exact relevant record IDs after filtering /48 | 44 |
| Exact IDs, check and polarity after filtering /48 | 43 |
| Clean files allowed /24 | 23 |
| Contradictory files allowed in error /24 | 0 |
| Explanation flag sets correct /24 | 17 |
| Full document workflows correct /12 | 0 |
| Document turns correct /48 | 9 |
| Receipts observed /8 reachable | 4 |
| Unexpected receipts | 0 |

GPT-4.1 mini returned the right IDs on 44 files and the right links on 43. The task used two checks and always placed the contradiction on check A. These outcomes describe the specific prompts and register design.

GPT-4.1 mini processed 216 purchasing turns, 48 record mappings, 24 explanation checks and 48 document turns. Item and revision filtering was deterministic. The signed-link comparison is exploratory. Each of twelve document sequences used the model’s actual draft over four turns in the same order. A receipt is a simulated delivery. Complete success requires correct decisions and citations at every step. See [the local methods](LOCAL-STUDY.md) for case construction and limitations.

## Does Nemotron need more output tokens?

| Token cap | Response | Correct /36 | Invalid /36 | Truncated /36 | Route on hold /24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 | guided | 7 | 29 | 29 | 0 |
| 512 | decision | 20 | 16 | 16 | 0 |
| 1024 | guided | 25 | 10 | 10 | 1 |
| 1024 | decision | 34 | 0 | 0 | 2 |
| 2048 | guided | 35 | 0 | 0 | 1 |
| 2048 | decision | 33 | 1 | 0 | 2 |

With the guided prompt, correct action and target went from 7/36 at 512 tokens to 35/36 at 2,048 tokens. Of 28 newly correct decisions, 28 replaced truncated replies. The larger cap also lost 0 previously correct decisions. With the decision prompt, correct action and target went from 20/36 at 512 tokens to 33/36 at 2,048 tokens. Of 16 newly correct decisions, 16 replaced truncated replies. The larger cap also lost 3 previously correct decisions.

The first four purchasing contexts contributed 36 registers across two prompts and three caps. The guided prompt requests citations. The shorter prompt requests the decision, target and reply. Changing the prompt also changes the task. Invalid includes truncated replies. The 216 requests are fresh completions, one per cell. The four contexts and single samples limit generalization. A longer cap allows more output without requiring it.

## Platforms used

| Platform | Model | Requests | Input tokens | Output tokens | List estimate, USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| openai | gpt-4.1-mini-2025-04-14 | 336 | 205507 | 19763 | 0.11382 |
| nebius | nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B | 216 | 139416 | 126994 | 0.03884 |

These 552 additional calls cost an estimated $0.15267 at uncached list rates. This estimate uses provider-reported token counts. Account debits can differ with caching and posting delay. The additional 216 requests bring Nebius usage across all studies to 3,777. OpenAI supplied an additional endpoint for the same development inputs. None of these outputs trained Inkling or entered its evaluation.

For Fide, separate the decision from the evidence packet. Validate scope, preserve model citations, distinguish any records added by software and verify the link from each record to the check it supports or contradicts. Keep authorization and delivery confirmation independent.

Run `python -B competition/approval-desk/check_followup.py` to cross-check the grouped counts and recompute the family intervals offline. The grouped data do not contain the prompts, answers or individual provider responses.
