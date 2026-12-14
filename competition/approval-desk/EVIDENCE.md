# Who should assemble the evidence?

A correct decision can have an incomplete audit trail. A complete-looking
file can also contain noise. We tested both failures on Nebius Token Factory
after fitting Inkling. The [hosted follow-up](HOSTED-STUDY.md) added 216
Nebius requests after the 3,561 covered here. The training corpus contains zero provider outputs.

## Same requests, different responsibility

A pilot and paired generation study used 393 requests on training prompts.
We then built 24 synthetic purchasing families with nine variants each.
Four endpoints answered the same 216 registers. We compared original and
citation-guided prompts plus two narrower prompt variants for the 72 eligible
routes, for 2,304 requests. A later decision-only arm added 864 requests.
It asked for an action, target and reply. Software attached current records
to ANSWER and ASK and the approval to DEFER. This changed both the response
format and the source of citations. We used JSON mode, temperature 0.2, one
sample per cell and a 1,024-token limit. GPT-OSS used low reasoning effort.
The other endpoints were Qwen3-30B-A3B-Instruct-2507, Gemma 3 27B IT and
Nemotron 3 Nano 30B A3B.

| Measure | Original | Guided | Decision only + software |
| --- | ---: | ---: | ---: |
| Valid correct action and target /864 | 650 | 636 | 698 |
| Invalid or truncated /864 | 61 | 116 | 3 |
| Proposed route on a required hold /576 | 68 | 70 | 80 |
| Passed the verifier /864 | 485 | 530 | 698 |
| Passed with the exact evidence set /864 | 356 | 475 | 490 |

The gate blocked all 80 proposals in the last column. Compared with guidance,
decision accuracy rose by 7.18 percentage points (95% paired family bootstrap
interval +4.86 to +9.49). Proposals on holds rose by 1.74 points (−0.87 to
+4.51). The interval includes zero. Effects varied by model. Of 95 newly
correct replies, 77 replaced invalid outputs. On 747 pairs where both outputs
parsed, the count fell from 635 to 621. This post hoc subset cannot identify
a causal effect on reasoning. Serving conditions could vary across calls.

## A narrower intervention

Replaying guided proposals and supplementing only cleared routes brought
verifier passes from 530 to 599 and exact passes from 475 to 544. It left
the underlying decisions unchanged. But consider a blue-folder note with
the correct item and revision. Adding this irrelevant note in scripted replay
contaminated the broadly assembled files on all 268 eligible guided proposals.
The verifier still accepted them. Supplied check links excluded the note in
all cases. Missing links forced abstention and incorrect links let the note
through. Supplied links are an upper bound. The model did not infer them.

Keep model citations distinct from system attachments. Require independently
validated links for supplementation and keep authorization outside generation.

## Check the arithmetic

Run `python -B competition/approval-desk/check_counts.py` from the repository
root. It verifies the three paired Inkling logs separately, sums the four model
tables and resamples the 24 families as intact groups 20,000 times with seed
4211. The files contain grouped observations. This checks aggregation without
reissuing provider requests. It cannot reproduce individual completions.
