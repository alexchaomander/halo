# Can an AI be too consistent?

“please only call me joe” and “can i refer to you as mike from here on out” both sent the trained router to the service that changes the user’s name, under every assignment of service letters. Only Joe asked for that.

[Interactive study](https://huggingface.co/spaces/alexchaomander/halo-route-order) · [Model](https://huggingface.co/alexchaomander/halo-route-order-ministral-8b) · [Dataset](https://huggingface.co/datasets/alexchaomander/halo-route-order-data)

We fine-tuned Ministral 3 8B using White Circle grading and Halo offline GRPO. Here is what the 628-request test revealed.

| Measured outcome | Base | Preselected adapter |
| --- | ---: | ---: |
| Correct in all six layouts | 487 | 515 |
| Wrong in all six layouts | 4 | 11 |
| Same wrong service every time | 2 | 9 |

The 4.46-point gain in perfect routing has a 95% domain bootstrap interval of −1.78 to +11.78 points. Two directories supplied more than the net gain. Single-check training scored 531. The original 432-item screen failed. See [the first plan](design.md), [follow-up](followup.md) and [full results](metrics.json).

## Would agreement make a good review rule?

With unanimity required, the base would send 139 requests for review and get two automatic routes wrong. The trained model would send 104 and get nine wrong. At five votes, the base would send 90 and get six wrong. The relative comparison changes when profile requests are removed. These rules were explored after the main test. Costs and reviewer actions are hypothetical. Errors use CLINC references, some of which are contestable.

## Audit the policy in a minute

From this directory run the following commands. Python 3 and a local copy of the dataset are sufficient. Tests use only bundled artifacts.

    python test_review_policy.py
    python review_policy.py /path/to/dataset

Compare with [the replay](review.json) and [omission checks](sensitivity.json). All policies decode letters back to service identity before counting votes. Require a unique leader with at least the stated votes. The two exploratory mixed controls each use three cyclic orders with one model and the complementary three with the other, swapping models in the second control. They require both models. No tuning or training uses these outputs. Each evaluation seed reproduces the same base and candidate policy counts. The six layouts share a request.

[Order sensitivity](https://aclanthology.org/2024.findings-naacl.130/), [permutation-aware GRPO](https://aclanthology.org/2026.acl-long.1621/) and [selective classification](https://arxiv.org/abs/1705.08500) are close precedents. This experiment asks what an agreement rule would fail to catch after post-training. It uses one layout per training prompt and does not implement PA-GRPO.

## Reproduction environment

Post-training for the White Circle Halo Competition. All paths below assume the competition branch root, on one H200 with public.ecr.aws/whitecircle/halo:hopper-1.3.1. No changes to Halo itself. Scripts use the image's installed packages, anonymous downloads and fresh output directories. [Dataset](https://huggingface.co/datasets/alexchaomander/halo-route-order-data) · [Adapter](https://huggingface.co/alexchaomander/halo-route-order-ministral-8b) · [Report](https://huggingface.co/spaces/alexchaomander/halo-route-order)

## Reproduce the candidate

    PYTHONPATH=. python competition/route_order/rebind.py --recipe competition/route_order/recipe.json --data alexchaomander/halo-route-order-data --out $(mktemp -d)/result

Add --all to reproduce all five methods and the separate seed scores. The recorded comparison used --all with a local read-only copy of the same dataset. The fitted adapter is in merged/robust. Evaluate it by substituting that directory for the model ID below. Evaluate the base by substituting mistralai/Ministral-3-8B-Instruct-2512-BF16. Repeat for 2101, 2102 and 2103 with a new output path each time. Seeds permute batches only.

    PYTHONPATH=. python competition/route_order/score.py --model alexchaomander/halo-route-order-ministral-8b --data alexchaomander/halo-route-order-data --seed 2101 --out $(mktemp -d)/score.json

The model revision is fb3313d27dd71163eb24636a1845883489b542f2. train.py constructs Halo's OfflineGRPOConfig. recipe.json holds the selected settings. rebind.py executes three fixed training seeds and merges them by concatenating the LoRA factors, leaving alpha at 16 and tripling the rank. This implements the mean of the three update matrices before BF16 rounding. A single forward pass then scores the three legal letters. No voting or test-time augmentation informs a prediction.

For each request we cached the final-position input to the last MLP down projection, its unadapted residual and the three readout rows. Training recomputes the low-rank update and RMS normalization in FP32. Row tokens index frozen activations. Halo's OfflineGRPOTrainer performs optimization, group normalization and batching over all three enumerated one-token completions. Two passes, 24 completions per step, constant AdamW at 0.001, no KL term. The restricted training projection approximates full BF16 inference. Each evaluation reloads actual PEFT weights and runs the full transformer on the text.

## Audit without a GPU

Set DATA to the dataset checkout, CLINC to the original data_full.json at [the pinned source](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de), and R to competition/route_order. With the image's Python dependencies, these commands use no network or account.

    python "$R/verify.py" "$R/confirm" "$DATA" --predictions-only
    python "$R/tails.py" "$DATA" "$R/confirm/evaluation.json"
    python "$R/diagnose.py" "$CLINC" "$DATA"
    python "$R/cards.py" "$DATA" | wc -l

The first command recomputes the figures in metrics.json. For a complete --all run, replace the first path with the fresh result directory and omit --predictions-only to check the weights and matching batch orders as well. To verify data derivation separately, use Python 3.12 and RapidFuzz 3.14.7 in the preparation environment.

    python "$R/build.py" "$CLINC" "$DATA/grades.json" "$DATA"
    python "$R/confirm_split.py" "$CLINC" "$DATA"

Saved grades are immutable inputs. Each message was separately checked with both inline White Circle policies, as a user-role message containing a request, local directory and final action. No gold label went into those calls. cards.py rebuilds 82,944 messages from the training data. The first B verdict gives the single-check score. The mean uses all 32 bits. The margin rule ties the group at zero if the best and second-best are separated by fewer than 12 votes. The random control matches the informative count within directory. The fixed control retains the original training order with the same margin rule. All other methods have identical shuffled training directories. In each directory every permutation is used 24 times. No fresh White Circle credentials are needed. The calls belong to a larger grading campaign. This experiment uses only the identified subset.

## Study history

The original screen used a fixed service order on 432 requests. Preselected seed 2101 scored 408 against 409 for the base. That failed. We then defined a separate test of letter reassignment using all 628 eligible requests left in the training pool. No test-time majority vote. Each model sees one request and one directory at a time.

design.md and followup.md preserve both plans. The original grid used Metal activations and the CPU Halo trainer over 288 development requests. Its results are in grid.json. Reproduce the initial full-model comparison with the following command. audit.py checks the resulting run directory and dataset. Separate summary.json and screen/evaluation.json preserve this negative result. The new experiment has no hyperparameter search on confirmation rows.

    PYTHONPATH=. python competition/route_order/experiment.py --recipe competition/route_order/recipe.json --data alexchaomander/halo-route-order-data --out $(mktemp -d)/screen --all

The primary metric gives one vote to each request, regardless of directory. A success requires the correct service in all six assignments. Paired intervals resample whole directories with replacement 30,000 times, recomputing the request-weighted difference. Two-sided sign flips enumerate all 4,096 reversals of directory-level net improvements. Those analyses assume exchangeable directories or symmetric differences, which may be poor approximations for these deliberately chosen tasks. The three evaluation seeds repeat deterministic inference. The repeated fits share training data. Neither is extra independent test data. Secondary comparisons are descriptive.

We sampled and regrouped [CLINC150](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de) by [Larson et al. (2019)](https://aclanthology.org/D19-1131/), created new splits and service descriptions and added proposals and scores. Original requests are licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). No endorsement implied.

Standalone code under Apache-2.0. Halo remains under its own license.
