# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: white-circle
- Team lead: @alexchaomander
- Branch of the public fork that holds the final code: codex/route-order

## What changed and why

We use White Circle rewards to train Ministral with Halo offline GRPO. We vary action letters at training time and suppress close reward contests. The base routed 487 of 628 requests correctly under every letter assignment (77.55%). The preselected adapter routed 515 (82.01%). Per-layout accuracy rose from 91.27% to 92.65%. White Circle evaluated 82,944 single-turn action proposals with two policies each. We used the 165,888 verdicts as offline GRPO rewards.

## Result

All-six success went from 77.5478% to 82.0064%. One NVIDIA H200, BF16 SDPA, batch 16, prompts under 160 tokens. Each of 628 requests must be correct on all six letter assignments. Greedy T/R/C. Rank 24 combines training seeds 2101, 2102 and 2103. Evaluation seeds vary batch order only.

With identical margin rewards, varying the training layout raised the all-six count from 457 to 515. The mean control scored 525 and random removal scored 523. All-layout failures rose from 4 for the base to 11 for the candidate. The original fixed-layout screen scored 408/432 versus 409/432. In an exploratory unanimity replay, reviews fell from 139 to 104 and automatic reference errors rose from 2 to 9. A five-vote base rule yielded 90 reviews and 6 errors. No human outcomes measured. See the per-fit points in submission.yaml and the complete prediction audit in route_order.

## How to reproduce

```bash
PYTHONPATH=. python competition/route_order/rebind.py --recipe competition/route_order/recipe.json --data alexchaomander/halo-route-order-data --out $(mktemp -d)/result
```

Allow 3 minutes on one H200. Append --all for controls.

## What it builds on

- Larson et al. (2019), CLINC150, CC BY 3.0, https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de
- Ministral 3 8B Instruct BF16, https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2
- Halo OfflineGRPOTrainer, https://github.com/whitecircle/halo/tree/b9da225f323f6deb8153d9db6b7fc401abca8b73
- White Circle grading API, https://whitecircle.com/

## Limits

One White Circle check beat the proposed margin rule, 531 to 515. The margin rule also trailed averaging and random removal. Kitchen and profile supplied 32 net gains, leaving a net loss of four across the other ten directories. This is a small English routing test with no general regression evaluation.

## Acknowledgment

- Rules read and accepted by: @alexchaomander, 2026-12-01
