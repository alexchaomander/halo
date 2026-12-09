"""Run one private Inkling mechanics smoke, or check its data on CPU only."""

import hashlib
import json
import math
import os
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from evaluate_inkling import CONFIG, METADATA_PINS, MODEL_ID, MODEL_REVISION, check_tokenizer, render_prompt

TRAINER = Path("/workspace/scripts/training/sft.py")
TRAINER_SHA = "22b192b0451d3c5f1e7ab726921b18398146df791138309a5cb014b233a57ec6"
OUTPUTS = Path("/outputs")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_labels(metadata):
    """Exercise Halo's SFT parser, row processor and collator without loading weights."""
    from transformers import AutoConfig, AutoTokenizer  # noqa: PLC0415
    from trl import SFTConfig  # noqa: PLC0415

    from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: PLC0415
    from halo.configs.parser import HaloArgumentParser  # noqa: PLC0415
    from halo.configs.script_arguments import ModelArguments  # noqa: PLC0415
    from halo.configs.sft import SFTScriptArguments  # noqa: PLC0415
    from halo.data.collators.factory import select_data_collator  # noqa: PLC0415
    from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs  # noqa: PLC0415
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415

    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    values = parser.load_values([str(CONFIG)])
    if metadata:
        values["use_cpu"] = True
    args, training, model, _ = parser.parse_dict(values)
    if (model.model_name_or_path, model.model_revision) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("Unexpected Inkling checkpoint.")
    if training.max_steps != 3 or training.push_to_hub or training.report_to or not args.train_on_completions_only:
        raise ValueError("Expected three completion-only steps with external reporting off.")
    if metadata:
        for name, expected in METADATA_PINS.items():
            if digest(metadata / name) != expected:
                raise ValueError(f"Unexpected metadata for {name}.")
    opts = {"local_files_only": bool(metadata), "token": False, "revision": MODEL_REVISION}
    config = AutoConfig.from_pretrained(metadata or MODEL_ID, **opts)
    tokenizer = AutoTokenizer.from_pretrained(metadata or MODEL_ID, **opts)
    check_tokenizer(tokenizer)
    eos = resolve_eos_token_ids(tokenizer, config)
    process = build_chat_row_processor(tokenizer, training.max_length, eos_token_ids=eos, **text_render_kwargs(args))
    collate = select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        assistant_message_template=args.assistant_message_template,
        model_config=config,
        packing=training.packing,
        padding_free=training.padding_free,
    )
    marker = tokenizer.convert_tokens_to_ids(args.assistant_message_template)
    lengths = []
    for line in Path(values["dataset"][0]).read_text().splitlines():
        row = json.loads(line)
        batch = collate([process(row)])
        ids, labels = (batch[key][0].tolist() for key in ("input_ids", "labels"))
        if ids.count(marker) != 1 or ids[-1] not in eos:
            raise ValueError("Missing or ambiguous Inkling completion.")
        start = ids.index(marker)
        if not start or labels != [-100] * start + ids[start:]:
            raise ValueError("Expected only the assistant span through EOS to be supervised.")
        if tokenizer.decode(ids[start:], skip_special_tokens=False).count(row["messages"][-1]["content"]) != 1:
            raise ValueError("The supervised span lost the decision.")
        lengths.append(len(ids))
    if len(lengths) != 10:
        raise ValueError("Expected exactly ten smoke rows.")
    return {"checked_rows": len(lengths), "tokens": [min(lengths), max(lengths)], "completion_mask": "passed"}


def check_losses(state):
    entries = [entry for entry in state["log_history"] if "loss" in entry]
    if state["global_step"] != 3 or [entry["step"] for entry in entries] != [1, 2, 3]:
        raise ValueError("Expected a logged loss at each of the three steps.")
    losses = [entry["loss"] for entry in entries]
    if not all(math.isfinite(value) and value > 0 for value in losses):
        raise ValueError("Non-finite or nonpositive training loss.")
    return losses


def check_reload(checkpoint):
    """Compare enabled and disabled adapter logits in a new process."""
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoConfig, AutoTokenizer  # noqa: PLC0415

    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415
    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model  # noqa: PLC0415

    losses = check_losses(json.loads((checkpoint / "trainer_state.json").read_text()))
    adapter = json.loads((checkpoint / "adapter_config.json").read_text())
    if (
        adapter["base_model_name_or_path"] != MODEL_ID
        or adapter["peft_type"] != "LORA"
        or adapter.get("revision") not in (None, MODEL_REVISION)
    ):
        raise ValueError("Wrong adapter identity.")
    opts = {"revision": MODEL_REVISION, "token": False, "local_files_only": True}
    config = AutoConfig.from_pretrained(MODEL_ID, **opts)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **opts)
    attention = apply_family_patches(config, "eager")
    base = auto_load_model(
        MODEL_ID, **opts, config=config, dtype=torch.bfloat16, attn_implementation=attention, device_map="cpu"
    ).to("cuda")
    finalize_loaded_model(base)
    model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False).eval()
    messages = json.loads(CONFIG.with_name("smoke.jsonl").read_text().splitlines()[0])["messages"][:-1]
    inputs = tokenizer(render_prompt(tokenizer, messages), add_special_tokens=False, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        enabled = model(**inputs, use_cache=False).logits[0, -1].float()
        with model.disable_adapter():
            disabled = model(**inputs, use_cache=False).logits[0, -1].float()
    delta = float((enabled - disabled).abs().max())
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("No finite adapter effect.")
    return {
        "losses": losses,
        "max_logit_delta": delta,
        "adapter_sha256": {
            name: digest(checkpoint / name) for name in ("adapter_model.safetensors", "adapter_config.json")
        },
    }


def require_resources():
    if not any(line.split()[4] == str(OUTPUTS) for line in Path("/proc/self/mountinfo").read_text().splitlines()):
        raise RuntimeError("Missing /outputs bucket mount.")
    available = next(
        line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")
    )
    if int(available) < 80 * 1024**2 or shutil.disk_usage(Path.cwd()).free < 100 * 1024**3:
        raise RuntimeError("Need 80 GiB available RAM and 100 GiB scratch.")
    gpu = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True
        )
        .strip()
        .splitlines()
    )
    if len(gpu) != 1 or "H200" not in gpu[0] or int(gpu[0].split(",")[-1]) < 96 * 1024:
        raise RuntimeError("Need one H200 with at least 96 GiB free.")
    return gpu[0]


def run_smoke(identity, metadata=None):
    if digest(TRAINER) != TRAINER_SHA:
        raise RuntimeError("Unexpected Halo trainer.")
    if metadata is not None:
        return {"mode": "cpu-preflight", **check_labels(metadata)}
    start = time.monotonic()
    device = require_resources()
    output = OUTPUTS / "approval-desk" / "inkling-smoke" / uuid4().hex
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        HF_HOME=str(Path.cwd() / "hf"),
        HALO_DATA_ROOT=str(Path.cwd() / "data"),
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        WANDB_MODE="disabled",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    receipt = {**identity, "device": device, "output": str(output), "model": MODEL_ID, "revision": MODEL_REVISION}
    for phase in ("labels", "train", "reload"):
        subprocess.run([sys.executable, __file__, phase, str(output)], check=True)
        receipt.update(json.loads(Path(phase + ".json").read_text()))
    receipt["elapsed_seconds"] = round(time.monotonic() - start, 3)
    with (output / "smoke-receipt.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
    return receipt


def phase_result(phase, output):
    if phase == "labels":
        return check_labels(None)
    if phase == "reload":
        return check_reload(output / "checkpoint-3")
    if phase != "train":
        raise ValueError("Unknown worker phase.")
    import torch  # noqa: PLC0415

    sys.argv = [str(TRAINER), str(CONFIG), f"--output_dir={output}"]
    runpy.run_path(str(TRAINER), run_name="__main__")
    return {
        "training_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "training_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


if __name__ == "__main__":
    phase, destination = sys.argv[1:]
    Path(phase + ".json").write_text(json.dumps(phase_result(phase, Path(destination))))
