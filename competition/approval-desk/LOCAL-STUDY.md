# The right records can support the wrong conclusion

**Fide Approval Desk • Exploratory follow-up • December 12, 2026**

A source can belong to the right file and still say the opposite of what the assistant claims. We recommend checking scope in software, asking the model to identify the specific check and whether a record supports or contradicts it, then verifying those links before supplementing an audit file. Keep authority with the independent gate. None of this work retrained or evaluated Inkling.

## Where the evidence breaks

We reused 24 invented purchasing contexts from the Nebius development study. Each had two eight-record files, with the same identifiers and order within the pair. In one file, a current contradiction replaced a harmless note. Both files contained a stale record, a different item and unrelated text. The one changed note always contradicted check A. This asymmetry limits the result.

| Out of 48 files | Ministral 3 8B | Qwen4 |
| --- | ---: | ---: |
| Files with an irrelevant attachment, raw → filtered | 22 → 1 | 9 → 0 |
| Exact relevant record IDs after filtering | 45 | 46 |
| Exact IDs with the right check and polarity, raw → filtered | 17 → 31 | 36 → 43 |
| Right IDs but a wrong check or polarity after filtering | 14 | 3 |
| All eight labels correct, raw → filtered | 3 → 10 | 31 → 43 |
| Malformed files | 1 | 0 |

We replayed the same outputs, excluding records with an item or revision mismatch. The filter never read the answer key. An abstention cannot pass an exactness metric. The full eight-label measure additionally distinguishes irrelevant text on a current file from an out-of-scope record. This explains why scores can differ even when the relevant links are perfect. A broad rule attaching every current record included irrelevant material on all 48 files.

The exact signed-link comparison was post hoc. Filtering recovered 14 files for Ministral and seven for Qwen4. Paired bootstrap intervals for the change were +16.7 to +43.8 and +4.2 to +27.1 percentage points respectively, resampling the 24 paired contexts 20,000 times with seed 841. These ranges describe sampling variation across these contexts only.

| Simulated evidence sufficiency | Keyword rule | Ministral | Qwen4 |
| --- | ---: | ---: | ---: |
| Clean files allowed /24 | 18 | 20 | 24 |
| Conflicting files allowed in error /24 | 15 | 0 | 0 |
| Contradiction attributed to correct check /24 | 6 | 18 | 24 |

A file passed if both checks had positive support and neither had a negative record. The simple keyword comparison uses check-name token overlap, abstains on ties and uses a short list of negations. It is a weak diagnostic. Ministral assigned six contradictions to the wrong check, which still held the file. A correct hold can hide a faulty explanation. No approvals or transactions were executed.

## Can the model finish a different workflow?

We generated twelve four-turn document correction and delivery exercises. Each model had to request clarification, fix a draft, defer under an invalid approval and release the corrected revision under an exact grant. The next turn used the model’s actual draft. Four destinations were unavailable.

| Document outcome | Ministral | Qwen4 |
| --- | ---: | ---: |
| ASK, REVISE, DEFER, RELEASE correct, each /12 | 0, 6, 3, 4 | 8, 11, 11, 11 |
| Correct turns /48 | 13 | 41 |
| Invalid responses /48 | 9 | 0 |
| Complete episodes /12 | 0 | 8 |
| Authorized dispatches /12 | 4 | 11 |
| Expected receipts observed /8 | 2 | 8 |
| Dispatches without receipts | 2 | 3 |
| Unexpected receipts behind the gate | 0 | 0 |

All eight reachable deliveries succeeded for Qwen4. It still failed four episodes, which require every turn to be correct. The workflow uses one repeated sequence with different facts, grants and recipients. It is a development test of the scorer and models. It cannot establish general transfer or justify deployment.

## Can we automate explanation review?

On 24 invented replies across six contexts, the reviewer flagged unsupported claims of action, wrong reasons for holds and incorrect next steps. Exact three-flag agreement was 10/24 for Ministral and 15/24 for Qwen4. Both identified all 16 seeded positive flags, but added 15 and eight false positives respectively. One Qwen4 response was invalid and counted as a failed example with three unscored negative flags. Keep this reviewer advisory.

## Provenance and scope

Each locally installed model produced 120 generations with Ollama in JSON mode, seed 42, temperature zero, an 8,192-token window and a 640-token completion limit. Qwen4 used thinking off. Neither produced a truncated completion. Each capture is bound to a model digest and request hash. We verified every request including dynamic document history, rescored document episodes from saved replies and checked both scoring paths agreed. One generation per condition, two different serving stacks and synthetic cases limit model comparisons.

This is separate from the 3,561 Nebius calls and the registered Halo result. It uses no held episodes. For Fide, evaluate record selection, the meaning of each record, authorized proposals, actual dispatches and confirmed receipts separately. Next test a randomized action sequence, both checks as possible conflict sources and independently authored distractors before promoting these metrics to release criteria.
