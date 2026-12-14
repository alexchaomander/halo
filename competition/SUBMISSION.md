# Fide Approval Desk

- Track: `ft-inkling` · Model: `thinkingmachines/Inkling-2-Mini`
- Team lead: @alexchaomander · Public fork branch: `submission`
- Best-use tracks: Nebius, Lovable, Firecrawl and OpenRouter

## Would you give this assistant more authority?

We would keep its authority unchanged. We used Halo 1.3.0 to fine-tune Inkling on 192 verified examples from a synthetic purchasing desk. The assistant asks for a record, waits for permission or proposes sending an item to review. A separate gate checks each proposed move. We trained one LoRA adapter for 48 steps at seed 42.

## Result

Inkling handled **12 of 50 cases correctly before training and 27 after (24% to 54%)** in each of three paired evaluations. A case passed only if every decision, required citation and final queue was correct. The gate blocked one invalid proposal from the trained model each time. No unauthorized move took effect.

The original assistant sent four of the 20 eligible cases to review. It gave unreadable replies on the other 16. The trained assistant sent 14 and held six. We counted explicit holds separately from unreadable replies. **Those six holds broke our preregistered condition.**

Across all cases, unreadable replies fell from 55 to zero. Every one of the 19 new passes involved an unreadable original reply. Where all original replies were readable, the original passed 12 of 12 cases and the trained assistant passed eight. How much of the gain reflects better judgment remains open.

## How to reproduce

Run the training command below from the checkout root in the Halo Hopper image. Budget about 5 minutes on one H200 for training, rounded up from the original 261.868-second trainer run. The estimate excludes evaluation and the separate adapter reload. We have not timed the full command with public downloads.

    python -c 'import yaml, subprocess; subprocess.run(yaml.safe_load(open("competition/submission.yaml"))["run"]["command"], shell=True, check=True)'

Use the [judge instructions](approval-desk/README.md#how-to-rerun-it) for `finetune.eval_command` in the Blackwell image. Run each arm on one RTX 6000 PRO at seeds 42, 43 and 44, batch size 1, greedy decoding and a 512-token cap. Each pair uses the same episodes, prompt, scorer and gate. A clean seed 42 replay matched all 250 reply hashes. See the [measurements](approval-desk/measured-results.json).

## Platforms used

Hugging Face Jobs ran training and evaluation. [Nebius Token Factory](approval-desk/NEBIUS.md) ran 3,777 separate synthetic requests. We prototyped the [article](approval-desk/SHOWCASE.html) and tested the [review game](approval-desk/review.html) in two private Lovable projects, then finished both locally. We used [Firecrawl Local](approval-desk/POLICY.md) to check what our gate could miss. We retained 22 of 25 public pages and built seven scripted contrasts. [OpenRouter](approval-desk/MODERN-REVIEW.md) ran 336 ratings. We tested two reviewers on 24 replies, then gave four newer reviewers those replies and 24 pairs with changing evidence.

In a separate test across nine model configurations, adding missing approval references raised verified replies from 1,168 to 1,334 out of 1,944 without changing a decision.

## What it builds on and limits

We used no material from other entries. Our tools included [Halo](https://github.com/whitecircle/halo/releases/tag/v1.3.0) and the [Inkling base](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9). We have yet to test this adapter on another workflow. Codex assisted with design, implementation, analysis and writing.

We used Codex for this project. We are withholding session logs because they include private account operations and unrelated work. We are not seeking an award based on coding-agent trajectories.

## Acknowledgment

- Rules read and accepted by: @alexchaomander, 2026-12-01
