# Choosing what to ask when the evidence is incomplete

- Track: `ft-hf` · Model: `Qwen/Qwen3-4B-Instruct-2507`
- Team lead: @alexchaomander · Public fork branch: `codex/missing-evidence`
- Best-use tracks: none

## Which report would settle the claim?

Given incomplete information, can a model tell what to ask next? We trained one LoRA adapter using Halo 1.3.1 offline GRPO. A program checked every possible total and rewarded correct answers. We tested three tasks independently. They covered judging a claim, choosing the most informative report and judging again after a disclosure.

## Result

On 2,400 fresh synthetic questions, Qwen averaged **778 correct answers before training and 1,046 after**. Yet a simple rule that picks the widest report and estimates totals using midpoints scored 60.25%. The model guessed less often when the answer was uncertain. It also withheld more answers when the evidence was sufficient.

Hugging Face Jobs scored both versions on one H200 with BF16, SDPA and up to 512 prompt tokens. We sampled one token from the allowed answers at temperature 0.3. The three draws used the same trained adapter.

| Correct by evaluation seed | 42 | 43 | 44 |
| --- | ---: | ---: | ---: |
| Fresh, base → tuned | 779 → 1,036 | 775 → 1,054 | 780 → 1,048 |
| Reworded and reordered | 746 → 1,003 | 758 → 999 | 752 → 999 |
| Earlier selection set | 746 → 1,053 | 759 → 1,049 | 749 → 1,046 |

## How to reproduce

Run the training command below from the checkout root in the Halo Hopper image. The fit uses seed 42 and 3,072 updates. Budget about 21 minutes on one H200 for training. The original trainer and checkpoint export took 1,200.389 seconds between log events. We rounded up for planning. We have not timed the full command with public downloads.

    python -c 'import yaml, subprocess; subprocess.run(yaml.safe_load(open("competition/submission.yaml"))["run"]["command"], shell=True, check=True)'

Run `finetune.eval_command` for each model and seed. Substitute the adapter ID from `finetune.checkpoint` for the base ID. Average the correct counts per model. See the [judge instructions](missing-evidence/README.md#judge-commands-on-one-h200) for the full comparison and offline audit.

## Limits

The tasks share a synthetic arithmetic structure. We supplied the final evidence independently of the model’s earlier choice. The test leaves open whether the model could choose a report and use it to resolve the same case.

## What it builds on

We used no material from other entries. Our tools included [Halo](https://github.com/whitecircle/halo/releases/tag/v1.3.1), [Qwen](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), Hugging Face Jobs, Transformers and PEFT. Codex assisted with design, implementation, analysis and writing.

We used Codex for this project. We are withholding session logs because they include private account operations and unrelated work. We are not seeking an award based on coding-agent trajectories.

## Acknowledgment

- Rules read and accepted by: @alexchaomander, 2026-12-01
