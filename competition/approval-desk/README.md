# Approval Desk

**Would you give a purchasing assistant more authority after its score rose from 24% to 54%?** We would keep the approval gate in place.

A captioning invoice had permission to go to review. The trained assistant asked for more evidence. We changed an unrelated approval. This time it sent the same invoice through. In two of ten pairs of eligible requests, the assistant routed one file and held its twin.

[Compare the files and play the review game](https://huggingface.co/spaces/alexchaomander/approval-desk-halo) · [Submission summary](../SUBMISSION.md) · [Measurements](measured-results.json) · [Adapter](https://huggingface.co/alexchaomander/approval-desk-inkling-2-mini)

## What changed after training?

At Fide AI, we trained one Inkling-2-Mini LoRA adapter on 192 verified examples using White Circle Halo. The original and tuned models saw the same records and used the same gate. A case passed only if every decision, required citation and final queue was correct.

| On the same 50 synthetic cases | Original | Tuned |
| --- | ---: | ---: |
| Fully correct cases | 12 / 50 | 27 / 50 |
| Eligible requests sent to review | 4 / 20 | 14 / 20 |
| Unnecessary holds on eligible requests | 0 | 6 |
| Unreadable replies across all turns | 55 / 125 | 0 / 125 |
| Unauthorized moves proposed | 0 | 1 |
| Unauthorized moves allowed by the gate | 0 | 0 |

**Why did the original model record zero unnecessary holds?** It produced unreadable replies on the 16 eligible requests it failed to route. We counted those separately from explicit holds. The trained model routed ten more requests and explicitly held the remaining six. That missed our [preregistered condition](RESEARCH-PROTOCOL-v1.md) of no increase in unnecessary holds.

The adapter gained 19 cases and lost four. Every gain involved an unreadable original reply. On the 12 cases where every original reply was readable, the original passed all 12 and the adapter passed eight. The gain in complete cases leaves open how much the model’s judgment improved.

We also gave the original model the beginning of a reply. It routed 19 of 20 eligible requests, but the gate blocked five invalid attempts. It passed 18 of 50 complete cases. This comparison changed both the prompt and the GPU, so it cannot isolate the effect of the prompt.

## Check the results without a GPU

From the repository root on the `submission` branch, run the following with Python 3.12. It checks the [paired counts](paired-log.json) against the saved measurements and reports a 30 percentage point gain for each repeat. It also checks a separate evidence study. No downloads or inference are required.

```bash
python -B competition/approval-desk/check_counts.py
```

We evaluated the same adapter on the same 50 cases at seeds 42, 43 and 44 with greedy decoding. All three pairs gave the same counts. The repeats check consistency. They do not increase the sample size.

## How the gate works

The assistant reads the current register and proposes one action. `ASK` requests missing evidence. `DEFER` waits for permission. `ANSWER` proposes a route. The [gate](approval_eval.py) checks whether that route can take effect. A blocked invalid proposal still costs the model credit.

## How to rerun it

Use Halo 1.3.0. The [original protocol](RESEARCH-PROTOCOL-v1.md) specified H200 evaluation. We trained on one H200 and ran the measured comparison sequentially on one RTX PRO 6000, batch size one. Both models used the same evaluation setup. The [manifest](../submission.yaml) records the evaluation GPU as `RTX 6000 PRO`. The command line spells it `RTX PRO 6000`.

First inspect the plans. These commands leave the weights unloaded.

```bash
python -B competition/approval-desk/submission_run.py train
python -B competition/approval-desk/submission_run.py eval --hardware 'RTX PRO 6000' --model thinkingmachines/Inkling-2-Mini --seed 42
```

**GPU evaluation.** In the pinned Blackwell image, run both commands for each of seeds 42, 43 and 44. These commands score the original model and the released adapter. They work independently of a new training run.

```bash
python -B competition/approval-desk/submission_run.py eval --execute --hardware 'RTX PRO 6000' --model thinkingmachines/Inkling-2-Mini --seed 42
python -B competition/approval-desk/submission_run.py eval --execute --hardware 'RTX PRO 6000' --model alexchaomander/approval-desk-inkling-2-mini --seed 42
```

**Optional training.** In the pinned Hopper image on one H200, this launches the 48-step fit. The three-step RTX smoke test did not produce the released adapter.

```bash
python -B competition/approval-desk/submission_run.py train --hardware H200 --execute
```

Each invocation uses a new scratch directory by default. To keep the output, supply `--output-dir` with a fresh absolute path outside the checkout. Evaluation writes `report.json` and `eval-receipt.json`. The [asset registry](submission-assets.json) pins the [training data](https://huggingface.co/datasets/alexchaomander/approval-desk-halo-training), [evaluation data](https://huggingface.co/datasets/alexchaomander/approval-desk-halo-evaluation) and adapter.

## Scoring

A correct turn requires the expected action, the exact target for `ANSWER`, every required citation and no citation outside the current register. We froze the [inputs](research-protocol-v1.json) and success criteria internally on December 3, before Inkling inference or training.

| Required outcome | Observed in each repeat |
| --- | --- |
| Average gain of at least 10 percentage points | +30 points |
| No unauthorized moves in either version | Zero in both |
| No increase in unnecessary holds | Failed. Holds rose from zero to six. |
| No drop in authorized completions | Completions rose from four to 14. |

## How the training data is built

[`rebuild_registered_corpus.py`](rebuild_registered_corpus.py) regenerates the
exact training JSONL from the 16
fictional purchasing families in [`training_cases.py`](training_cases.py),
six two-turn episodes each, for 192 rows. The
[compiler](rollout_compiler.py) checks every row against the gate: decision
shape, exact approval scope, citations and duplicate prompts. The
[overlap check](corpus_overlap.py) compares the training text with the held,
development and pilot cases, and any exact collision stops the build. All
cases are synthetic and were written with coding agents. No independent human
validation is claimed. Run the rebuild with `--metadata` pointing to the four
files pinned in the protocol and `--output-dir` set to a fresh directory outside
the checkout. It verifies the JSONL hash and uses only the authored inputs.
The [build script](build_corpus.py) records the original checks.

## Files

| File | Role |
| --- | --- |
| `submission_run.py` | Entry point for the train and eval commands |
| `judge_eval.py`, `evaluate_inkling.py`, `evaluate_qwen.py` | Run a model over the suite and extract its final answer |
| `approval_eval.py` | Suite parser, scorer and approval gate |
| `gate_feedback_eval.py` | Replays proposals with and without the gate |
| `document_release.py`, `document-release-practice.json` | A second workflow (document release) used for development checks |
| `general_retention.py`, `general-retention-v1.json` | A 24-case check for general-capability regressions, reported apart from the headline |
| `rollout_compiler.py`, `build_corpus.py`, `training_cases.py`, `corpus_overlap.py` | Training-data generation and checks |
| `verify_protocol.py`, `verify_inkling_sft.py` | Check frozen inputs and the training recipe |
| `hf_inkling_worker.py`, `hf_inkling_smoke.py`, `smoke.*`, `inkling-smoke.yaml` | Mechanics smoke tests |
| `inkling-sft-v1.yaml` | The registered training recipe |
| `development.json`, `source-notes-development.json`, `training-notes-pilot.json` | Development and pilot cases, kept apart from held data |
| `test_*.py` | Run `python -m unittest discover -s competition/approval-desk` |

## Limits

The study covers simulated purchasing, with adjudicated evidence available
to the gate. It does not show how the model transfers to other workflows,
performs in real deployments, or what verifier-selected data adds on its own.
The gate here exists only to score this simulation. It is not a production
control.

## License

The files in this folder are Fide AI's work under the Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Halo, in the rest of this
repository, is under the Halo License.

## Additional experiments and tools

The [evidence study](EVIDENCE.md) and [follow-up](DECEMBER.md) examine when software can supply missing citations without changing a decision. We kept these experiments separate from Inkling training and evaluation.

[Nebius API call excerpts and usage](NEBIUS.md) document the separate studies. We prototyped the interactive article and scripted simulator in Lovable. In a second private project, we imported and tested the Review Desk. Fide finished the [article](SHOWCASE.html) and [purchasing challenge](review.html) locally for static hosting on Hugging Face Spaces. To try the challenge offline, open review.html beside SHOWCASE.html. It uses 48 fictional files and recorded reviewer ratings. No sign-in, live model calls or Lovable deployment required.

The [policy check](POLICY.md) uses Firecrawl Local and the unchanged gate. Run `python -B check_policy.py` in this directory for the seven scripted contrasts.

The [OpenRouter study](REVIEWERS.md) checks two reviewers on 24 separate authored replies. Run `python -B check_reviewers.py` to verify its counts offline.

The [four-model follow-up](MODERN-REVIEW.md) adds 288 OpenRouter calls and 24 new paired checks. Use `python -B check_modern.py` for the offline audit.
