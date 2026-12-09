# Fide Approval Desk

Draft for `ft-inkling` · `thinkingmachines/Inkling-2-Mini`

Team lead: @alexchaomander

Branch: `submission`. Results are pending.

## What changed and why

Approval Desk evaluates purchasing decisions when evidence and approval
change. A synthetic invoice request can stay on hold when its approval
covers an old revision, then resume when a fresh grant covers the exact
route. The harness records the model's proposed action and citations, the
gate's check, and the simulated queue outcome. The training-data compiler
admits synthetic proposals with valid actions, targets and references. We
plan to use Halo LoRA supervised fine-tuning and compare the Inkling adapter
against prompted Inkling-2-Mini with the same input, output handling and gate.

## Result

The headline is the percentage of fully correct held purchasing episodes.
Each episode requires correct decisions and citations throughout and the
expected queue outcome. Base and tuned results are pending. The report will
also show family results, authorized completions, needless holds,
unauthorized proposals and observed queue effects.

## How to reproduce

The judge command extracts Inkling's final answer and passes it to the
shared scorer. Both arms have passed scripted development fixtures. The
trained adapter and clean GPU rerun are pending. See
[How to rerun it](approval-desk/README.md#how-to-rerun-it) and the frozen
[research protocol](approval-desk/RESEARCH-PROTOCOL-v1.md).

## What it builds on

The planned comparison uses Halo, the public Inkling-2-Mini checkpoint, and
synthetic Approval Desk fixtures. Final reuse attribution is pending review.

## Limits

The study covers simulated purchasing with adjudicated evidence available to
the gate. Transfer, real deployment performance and the incremental effect
of verifier-selected data require separate comparisons.

## Acknowledgment

- Rules read and accepted by: @alexchaomander, 2026-12-01
