"""Offline CPU check of the registered Inkling SFT inputs in the pinned Halo image."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from evaluate_inkling import (
    END,
    EOS,
    METADATA_PINS,
    MODEL,
    MODEL_ID,
    MODEL_REVISION,
    TEXT,
    check_tokenizer,
    render_prompt,
)

RECIPE = "inkling-sft-v1.yaml"
INPUTS = {
    RECIPE: "e6c4b747f9dbd319c8378276b15890711a3b4f9337e701875e587e0a350faf77",
    "training.jsonl": "3f36e026250617bf70d2af7be9f1d05eb8f24b4acfc156436ec05a12e08efa72",
}
TRAINER_SHA = "22b192b0451d3c5f1e7ab726921b18398146df791138309a5cb014b233a57ec6"


def check_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected input digest for {path.name}.")


def check_batch(tokenizer, messages, batch):
    prefix = render_prompt(tokenizer, messages[:-1])
    reply = MODEL + TEXT + messages[-1]["content"] + END + EOS
    prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
    reply_ids = tokenizer.encode(reply, add_special_tokens=False)
    ids, labels = (batch[key][0].tolist() for key in ("input_ids", "labels"))
    if ids != prompt_ids + reply_ids:
        raise ValueError("Halo tokens differ from the judge prefix and complete native decision.")
    if labels != [-100] * len(prompt_ids) + reply_ids:
        raise ValueError("Incorrect assistant-only label mask.")
    return len(ids), len(reply_ids)


def verify(metadata):
    from transformers import AutoConfig, AutoTokenizer  # noqa: PLC0415
    from trl import SFTConfig  # noqa: PLC0415

    from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: PLC0415
    from halo.configs.parser import HaloArgumentParser  # noqa: PLC0415
    from halo.configs.script_arguments import ModelArguments  # noqa: PLC0415
    from halo.configs.sft import SFTScriptArguments  # noqa: PLC0415
    from halo.data.collators.factory import select_data_collator  # noqa: PLC0415
    from halo.data.conversation import resolve_json_value, template_column_kwargs  # noqa: PLC0415
    from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs  # noqa: PLC0415
    from halo.data.sources.loading import load_datasets_auto  # noqa: PLC0415
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415

    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    values = parser.load_values([str(Path(RECIPE).resolve())])
    values["use_cpu"] = True
    args, training, model, _ = parser.parse_dict(values)
    if (model.model_name_or_path, model.model_revision) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("Unexpected checkpoint.")
    if training.push_to_hub or training.report_to or training.do_eval or args.test_size is not None:
        raise ValueError("Unexpected reporting, evaluation or test split.")
    datasets, preprocessed = load_datasets_auto(
        args.dataset,
        args.test_size,
        args.dataset_ratio,
        conversation_field=args.conversation_field,
        template_columns=template_column_kwargs(args),
    )
    rows = datasets["train"]
    batch_size = training.per_device_train_batch_size * training.gradient_accumulation_steps
    if preprocessed or len(rows) != 192 or training.max_steps * batch_size != len(rows):
        raise ValueError("Expected one pass over 192 raw rows on one device.")
    config = AutoConfig.from_pretrained(metadata, local_files_only=True, token=False)
    tokenizer = AutoTokenizer.from_pretrained(metadata, local_files_only=True, token=False)
    check_tokenizer(tokenizer)
    process = build_chat_row_processor(
        tokenizer,
        training.max_length,
        eos_token_ids=resolve_eos_token_ids(tokenizer, config),
        **text_render_kwargs(args),
    )
    collate = select_data_collator(
        tokenizer,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template,
        model_config=config,
        packing=training.packing,
        padding_free=training.padding_free,
    )
    conversations = [json.loads(line)["messages"] for line in Path("training.jsonl").read_text().splitlines()]
    expected = {messages[-2]["content"]: messages for messages in conversations}
    tokens = supervised = 0
    for row in rows:
        messages = resolve_json_value(row["messages"])
        if expected.pop(messages[-2]["content"], None) != messages or row["reasoning_effort"] != "none":
            raise ValueError("Loaded conversation differs from the frozen input or repeats a prompt.")
        length, completion = check_batch(tokenizer, messages, collate([process(row)]))
        tokens += length
        supervised += completion
    if expected or (tokens, supervised) != (142195, 17450):
        raise ValueError("Token counts or coverage differ from the reviewed corpus.")
    return {
        "mode": "offline-cpu",
        "inputs": INPUTS,
        "rows": len(rows),
        "tokens": tokens,
        "supervised_tokens": supervised,
        "placeholder_rows": len(datasets["test"]),
        "steps": training.max_steps,
        "seed": training.seed,
        "prefix_and_labels": "passed",
        "launch_authorized": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", type=Path, required=True)
    cli.add_argument("--metadata", type=Path, required=True)
    options = cli.parse_args()
    local_metadata = options.metadata.resolve()
    os.chdir(options.stage)
    for filename, pin in INPUTS.items():
        check_file(Path(filename), pin)
    for filename, pin in METADATA_PINS.items():
        check_file(local_metadata / filename, pin)
    check_file(Path("/workspace/scripts/training/sft.py"), TRAINER_SHA)
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", CUDA_VISIBLE_DEVICES="", WANDB_MODE="disabled")
    sys.stdout.write(json.dumps(verify(local_metadata), sort_keys=True) + "\n")
