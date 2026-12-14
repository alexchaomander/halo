# Missing Evidence

**You can open one of four reports. Which one is most likely to settle a claim?**

Start with 685 points. Each report adds one number. You want to know whether the final total will be 942 or less. You can see each report’s possible values, but you can reveal only one report.

| Report A | Report B | Report C | Report D |
| --- | --- | --- | --- |
| 69, 127, 128 | 2, 9, 14 | 74, 85, 89 | 22, 26, 32 |

<details>
<summary>Which report would you open?</summary>

Open D. If it shows 26, the highest possible total is 685 + 128 + 14 + 89 + 26 = 942. A 22 also settles the question. A 32 leaves it open. With equally likely values, D gives a definite answer two times out of three. Each other report settles it only once.

</details>

This example comes from the training set. [Try the interactive puzzle](https://huggingface.co/spaces/alexchaomander/halo-missing-evidence) · [Submission summary](../SUBMISSION.md) · [Measurements](measurements.json) · [Adapter](https://huggingface.co/alexchaomander/halo-missing-evidence-qwen3-4b)

## Where did training help?

We used White Circle Halo to fine-tune Qwen3-4B-Instruct-2507. On 2,400 fresh synthetic questions, it averaged **1,046 correct answers, up from 778**. Choosing a useful report improved the most. A simple rule still beat the trained model on all three tasks.

| Accuracy on fixed choices | Original | Tuned | Simple rule |
| --- | ---: | ---: | ---: |
| Judge the claim now | 37.04% | 38.92% | 66.00% |
| Choose a report | 27.42% | 43.96% | 48.75% |
| Judge after seeing a value | 32.79% | 47.88% | 66.00% |
| **All 2,400 questions** | **32.42%** | **43.58%** | **60.25%** |

The gain was **11.17 percentage points** before rounding the scores. A paired 95% bootstrap interval ran from 9.58 to 12.69 points. We resampled 400 families of questions 5,000 times. The interval describes uncertainty across families for one adapter.

**A higher score can hide a bad habit.** The simple rule opens the report with the widest range and estimates totals using midpoints. It always gives a definite verdict, even when the evidence leaves both answers possible. The tuned model also guessed on 53.62% of unresolved judgments, down from 58.70%. On answerable judgments it withheld an answer 39.58% of the time, up from 37.15%. When all possibilities are known, [checking them exactly](oracle.py) solves the task.

Each task had 800 questions. We chose the disclosed value independently of the model’s report choice. These results leave open whether a model can ask a useful question and then use the answer in the same case.

## Check the results without a GPU

Run from the repository root on the `codex/missing-evidence` branch with Python 3.12. The first command checks the generated data for overlap. The second uses `huggingface_hub` to download the [dataset and saved scores](https://huggingface.co/datasets/alexchaomander/halo-missing-evidence-data) and adapter, checks [file hashes](inputs.json), and recomputes the paired statistics. It performs no model inference.

```bash
python -B competition/missing-evidence/overlap.py
python -B competition/missing-evidence/reproduce.py audit
```

For offline use, append `--local /path/to/mirror` to the audit command. The directory must contain `dataset/` and `model/` with the files listed in [inputs.json](inputs.json). The audit compares the generated test sets with `eval.json` and the statistics from `scores.json` with [measurements.json](measurements.json).

## Study design

We used offline GRPO with binary rewards from an exhaustive solver. Of 24,576 synthetic training groups, 9,112 contained both correct and incorrect answers. Each group had four draws with replacement at temperature 1. The first 1,024 groups used seed 1729 and the remaining 23,552 used seed 2753.

The initial supervised comparison missed its goals. After comparing training scales, we selected the largest exact-reward adapter and [froze the confirmation plan](PROTOCOL.md) before scoring the fresh set, called `continuation` in the code. The selected checkpoint came from one epoch and 3,072 updates. See the [recipe](M8.yaml) and [training history](training-state.json).

We sampled one token at temperature 0.3 from the allowed answers. Scores average draws at seeds 42, 43 and 44 from one trained adapter. An extra algorithmic instruction gave the original model 31.21% overall. Rewording questions also changed report order, so we cannot separate those effects. Numerical evidence differs across splits, but the templates and arithmetic structure recur.

On all 800 report-choice questions, the original model assigned less than 1% of its next-token probability to the allowed letters combined. The tuned model assigned more than 99% on all 800. This measures answer format. The accuracy table measures which letter it chose after restricting the choices. Neither test evaluates a free-form explanation.

## Judge commands on one H200

Use the `public.ecr.aws/whitecircle/halo:hopper-1.3.1` image. The [manifest](../submission.yaml) provides `finetune.eval_command` for one model and seed. Run both commands with each of 42, 43 and 44 to score the fresh set. Append `--stage-only` to validate the files without loading weights.

```bash
python -B competition/missing-evidence/judge_one.py --model Qwen/Qwen3-4B-Instruct-2507 --seed 42
python -B competition/missing-evidence/judge_one.py --model alexchaomander/halo-missing-evidence-qwen3-4b --seed 42
```

For a retrained adapter, pass its local PEFT directory as `--model`. For new items, use `--cases FILE` with a JSON array of records containing `id`, `task`, `prompt` and `answer` in the evaluation format. Only prompt and task control predictions. Report new tests separately.

The [paired driver](reproduce.py) runs the original model, the additional prompt and the adapter across the earlier selection set, the fresh set and its reworded version. The individual `base` and `adapter` modes restrict scoring to the fresh set.

```bash
python -B competition/missing-evidence/reproduce.py compare
```

The [GPU log](evaluation-log.json) records 119.43 seconds inside the scoring function, excluding initialization and public adapter staging. We checked the separate model and seed interface offline using saved scores. The earlier cached GPU rehearsal covered the paired driver. We have no cold-start measurement of the separate commands.

## Training

For a new fit, use `run.command` in the [manifest](../submission.yaml). It stages the recipe and corpus in a unique scratch directory. Append `--stage-only` to check preparation without starting the trainer. The historical `finetune.command` records the original paths.

Alternatively, in a fresh container the following command creates `/tmp/missing-evidence` and launches training. That directory must be absent beforehand. Choose one training path.

```bash
python -B competition/missing-evidence/reproduce.py train
```

To regenerate the training data, run [generate.py](generate.py) with a fresh destination directory. The default loads the [pinned Qwen model](backend.py) on a GPU. Append `--recorded /path/to/dataset` for offline reconstruction from the two saved training-score files.

```bash
python -B competition/missing-evidence/generate.py /tmp/recreated
```

Fide AI · White Circle Halo Competition · `ft-hf` · [Attribution and license](NOTICE.md)
