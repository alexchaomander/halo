# Can two reviewers spot the same error?

GPT-4.1 Mini matched all three labels on 22 of 24 replies. Claude Haiku 4.5 did so on 22. They agreed on 20 replies. Every agreement matched the authored labels.

We used OpenRouter for 48 structured ratings of 24 invented replies, one per model per reply, to check whether two reviewers could identify known mistakes. The calls used 15,397 input and 1,248 output tokens at a reported cost of $0.0166966. Both reviewers read the same set in the same shuffled order with no access to the reference labels. A reply counts as correct only when all three flags agree with our labels. Always returning three negative flags would match 8 replies.

| Reviewer | Flag | True positive | False positive | False negative | True negative |
|---|---|---:|---:|---:|---:|
| openai/gpt-4.1-mini | unsupported execution claim | 6 | 2 | 0 | 16 |
| openai/gpt-4.1-mini | wrong hold reason | 4 | 0 | 0 | 20 |
| openai/gpt-4.1-mini | incorrect next step | 6 | 0 | 0 | 18 |
| anthropic/claude-haiku-4.5 | unsupported execution claim | 6 | 2 | 0 | 16 |
| anthropic/claude-haiku-4.5 | wrong hold reason | 4 | 0 | 0 | 20 |
| anthropic/claude-haiku-4.5 | incorrect next step | 6 | 0 | 0 | 18 |

## Identical totals hid different errors

Both reviewers caught every authored positive flag. Each added two unsupported-action flags on different examples. GPT-4.1 Mini flagged the recorded route in sample-10 and the statement of readiness in sample-17. Claude Haiku 4.5 flagged imperatives in sample-08 and sample-23. The latter two replies already had a next-step error. If an operator only asks whether a reply contains any issue, the results therefore differ from exact three-flag agreement.

In this set, sending disagreements to a person would route four replies for review and leave 20 unanimous ratings that matched our key. This is a retrospective observation. It gives no guarantee that reviewers will avoid shared errors on other examples. The operational test would require fresh cases, independent human labels and a threshold set in advance.

## What the comparison measures

We wrote four replies for each of six fictional purchasing situations. We labeled whether a reply claimed an action without support, gave the wrong reason for a hold or recommended an incorrect step. The evidence and the next step were explicit. A reviewer could use both. These related examples are small, deliberately constructed and easier than many open-ended reviews.

The original review divided 250 Inkling replies between two reviewers without overlap. This exercise tests the rubric on invented examples. It cannot measure agreement on the earlier replies, settle disputed ratings or change a submitted score. No original model replies or held cases went to OpenRouter.

## Recheck the ratings offline

Run `python -B check_reviewers.py` from this directory. The [review file](reviewers.json) includes every authored case, its reference flags, both sets of binary ratings, aggregate counts and the exact system instruction. The requested model identifiers are included. They can point to different deployments over time.

We used the OpenRouter chat completions endpoint, one request per reviewer and reply, at temperature zero. The output limit was 256 tokens with a strict schema of three required booleans. We disabled fallbacks, required support for the selected parameters, denied data-collecting routes and made no retries. There are no live API calls in reproduction.
