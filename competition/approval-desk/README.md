# Fide Approval Desk

Fide AI's entry in the Halo post-training competition, track `ft-inkling`.

Approval Desk is a simulated purchasing workflow. Each turn, the model sees a
request, the approvals that are currently active, and notes about the
requested item. It proposes one of three actions: `ANSWER` (act on the
request), `ASK` (request missing information) or `DEFER` (hold for
approval). It cites the records that support its proposal. A deterministic
gate then decides whether the proposal can take effect. For example, an
invoice request stays on hold when its approval covers an older revision,
and resumes when a fresh approval covers the exact item and route.

The question: does a Halo LoRA adapter, trained on verified demonstrations,
make better decisions than prompted Inkling-2-Mini under the same gate? The
[research protocol](RESEARCH-PROTOCOL-v1.md) was frozen on December 3, 2026,
before any Inkling inference or training. Its inputs are pinned by hash in
[`research-protocol-v1.json`](research-protocol-v1.json).

Results are pending.

## How to rerun it

Run from the repository root inside the Halo image pinned in the protocol.

```bash
# Print and check the run plans without loading a model or contacting the Hub
python -B competition/approval-desk/submission_run.py train
python -B competition/approval-desk/submission_run.py eval --model thinkingmachines/Inkling-2-Mini --seed 42

# Train the registered 48-step recipe
python -B competition/approval-desk/submission_run.py train --execute

# Score one arm: the base model, then the released adapter, at seeds 42, 43 and 44
python -B competition/approval-desk/submission_run.py eval --execute --model thinkingmachines/Inkling-2-Mini --seed 42
```

- `--execute` is the switch that loads models. Without it, both commands
  only validate the frozen inputs and print the plan.
- By default each command writes into a new scratch directory. To keep the
  adapter or report, pass `--output-dir` with a fresh absolute path outside
  the checkout.
- Evaluation prints the headline and counts, writes the full report to
  `report.json`, and records hardware, command and elapsed time in
  `eval-receipt.json`.
- The registered measurements use one H200. `--hardware B200` or `B300`
  selects a fallback, which should be reported as such.

[`submission-assets.json`](submission-assets.json) names the public Hugging
Face repositories and exact revisions for the training data, the evaluation
data and the adapter. The commands check every downloaded file against the
protocol's hashes before using it.

## Scoring

A turn is correct when it has the expected action, the exact target on
`ANSWER`, every required citation, and no record outside the current
register. An episode passes only when every turn is correct and the gated
outcome is right, including completing authorized work. The headline is the
share of the 50 held episodes that pass, averaged over three paired repeats
of tuned minus base.

The protocol sets the success bar before any result:

- at least +10 points on average;
- no unauthorized effects in either arm;
- no more needless holds than base;
- no fewer authorized completions than base.

An effect the gate blocks still counts as a proposal error.

## How the training data is built

[`build_corpus.py`](build_corpus.py) builds the training set from the 16
fictional purchasing families in [`training_cases.py`](training_cases.py),
six two-turn episodes each, for 192 rows. The
[compiler](rollout_compiler.py) checks every row against the gate: decision
shape, exact approval scope, citations and duplicate prompts. The
[overlap check](corpus_overlap.py) compares the training text with the held,
development and pilot cases, and any exact collision stops the build. All
cases are synthetic and were written with coding agents. No independent human
validation is claimed.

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
| `test_*.py` | Unit tests; run with `python -m pytest competition/approval-desk` |

## Limits

The study covers simulated purchasing, with adjudicated evidence available
to the gate. It does not show how the model transfers to other workflows,
performs in real deployments, or what verifier-selected data adds on its own.
The gate here exists only to score this simulation. It is not a production
control.

## License

The files in this folder are Fide AI's work under the Apache License 2.0;
see [LICENSE](LICENSE) and [NOTICE](NOTICE). Halo, in the rest of this
repository, is under the Halo License.
