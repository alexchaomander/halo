"""Exact scoring functions from the pinned evaluation worker."""
MODEL = "Qwen/Qwen3-4B-Instruct-2507"

REV = "cdbee75f17c01a7cc42f958dc650907174af0554"

STRONG = (
    "For a decision, compare both the smallest and largest possible total with the claim, "
    "applying any new observation. For a question, fix each possible value of a report in turn, "
    "count values for which both extremes imply the same verdict, then choose the report with "
    "the highest count. Check strict versus inclusive thresholds. Give only the requested token."
)

def load_base(precision="bf16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = {}
    if precision != "bf16":
        from transformers import BitsAndBytesConfig

        if precision == "int8":
            options["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif precision == "nf4":
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            raise ValueError("unsupported precision")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=REV, padding_side="left", trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REV,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        **options,
        trust_remote_code=False,
    ).eval()
    return model, tokenizer

def label_scores(model, tokenizer, rows, strong=False):
    """Score complete single-token legal replies from unmodified next-token logits."""
    import torch

    labels = ("YES", "NO", "UNKNOWN", "A", "B", "C", "D")
    encoded = [tokenizer.encode(x, add_special_tokens=False) for x in labels]
    if any(len(ids) != 1 for ids in encoded) or len({ids[0] for ids in encoded}) != len(
        labels
    ):
        raise ValueError("complete single-token replies required")
    ids = [x[0] for x in encoded]
    print("closed label IDs", ids, flush=True)
    scores = []
    for start in range(0, len(rows), 64):
        part = rows[start : start + 64]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    dict(
                        role="user",
                        content=r["prompt"] + ("\n" + STRONG if strong else ""),
                    )
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in part
        ]
        tokens = tokenizer(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")
        if tokens.input_ids.shape[1] > 512:
            raise ValueError("prompt length")
        with torch.inference_mode():
            outputs = model(
                input_ids=tokens.input_ids,
                attention_mask=tokens.attention_mask,
                use_cache=False,
                logits_to_keep=1,
            )
            logp = outputs.logits[:, -1, :].float().log_softmax(dim=-1)[:, ids].tolist()
        for row, values in zip(part, logp, strict=True):
            wanted = range(3, 7) if row["task"] == "ask" else range(3)
            scores.append({labels[idx]: values[idx] for idx in wanted})
    return scores

def sample(scores, seed, count=1, temperature=0.3):
    import math
    import random

    rng = random.Random(seed)
    answers = []
    for row in scores:
        weights = [
            math.exp((v - max(row.values())) / temperature) for v in row.values()
        ]
        answers.extend(rng.choices(list(row), weights=weights, k=count))
    return answers
