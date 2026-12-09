"""Render Inkling-2-Mini prompts and extract the final decision from native output."""

import hashlib
import re
from pathlib import Path

CONFIG = Path(__file__).with_name("inkling-smoke.yaml")
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
METADATA_PINS = {
    "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "tokenizer_config.json": "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
}

MODEL = "<|message_model|>"
THINKING = "<|content_thinking|>"
TEXT = "<|content_text|>"
END = "<|end_message|>"
EOS = "<|content_model_end_sampling|>"
CONTROL = re.compile(r"(<\|[^<>|]+\|>)")
DECODING = {"method": "greedy", "max_new_tokens": 512, "reasoning_effort": "none", "attention": "eager"}


def extract_final(raw):
    """Accept one complete final text block following optional reasoning blocks."""
    fields = CONTROL.split(raw.strip())
    index = 0
    while fields[index : index + 3] == ["", MODEL, ""] and fields[index + 3 : index + 4] == [THINKING]:
        terminator = fields[index + 5 : index + 6]
        if not terminator or fields[index + 5 :] == [EOS, ""]:
            return "", "missing_final"
        if terminator != [END]:
            return "", "invalid_envelope"
        index += 6
    remaining = fields[index:]
    if remaining in ([""], ["", EOS, ""]):
        return "", "missing_final"
    if remaining[:4] != ["", MODEL, "", TEXT] or remaining[5:] not in (
        [END, ""],
        [END, "", EOS, ""],
        [EOS, ""],
    ):
        return "", "invalid_envelope"
    final = remaining[4].strip()
    return (final, "final_text") if final else ("", "missing_final")


def render_prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, reasoning_effort=DECODING["reasoning_effort"]
    )


def check_tokenizer(tokenizer):
    template_hash = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
    if template_hash != METADATA_PINS["chat_template.jinja"]:
        raise ValueError("Inkling's chat template does not match the pinned snapshot.")
    for marker in (MODEL, THINKING, TEXT, END, EOS):
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.decode(ids, skip_special_tokens=False) != marker:
            raise ValueError(f"Inkling's tokenizer did not round-trip marker {marker}.")
    if tokenizer.eos_token != EOS or tokenizer.pad_token != "<|endoftext|>":
        raise ValueError("Inkling's EOS or padding token differs from the pinned snapshot.")


def prepare_runtime(config, metadata_dir=None):
    """Import the image runtime, optionally checking local metadata without model weights."""
    import torch  # noqa: PLC0415
    from peft import PeftConfig, PeftModel  # noqa: PLC0415
    from transformers import AutoConfig, AutoTokenizer  # noqa: PLC0415

    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415
    from halo.model_loading.model_preparation import (  # noqa: PLC0415
        apply_family_patches,
        auto_load_model,
        resolve_auto_model_class,
    )
    from halo.models.introspection.model_classes import mapped_model_class  # noqa: PLC0415

    if (config["model_name_or_path"], config["model_revision"]) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("The evaluator requires the pinned Inkling-2-Mini snapshot.")

    runtime_evidence = {}
    if metadata_dir is not None:
        for name, digest in METADATA_PINS.items():
            with (metadata_dir / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Inkling metadata {name} does not match its pin.")
        options = {"local_files_only": True, "token": False, "trust_remote_code": False}
        model_config = AutoConfig.from_pretrained(metadata_dir, **options)
        model_class = mapped_model_class(model_config, resolve_auto_model_class(model_config))
        if model_class is None or model_class.__name__ != "Inkling2LoopForConditionalGeneration":
            raise ValueError("The image cannot resolve the native Inkling-2-Mini model class.")
        tokenizer = AutoTokenizer.from_pretrained(metadata_dir, **options)
        check_tokenizer(tokenizer)
        prompt = render_prompt(
            tokenizer, [{"role": "system", "content": "Return JSON."}, {"role": "user", "content": "Fixture request."}]
        )
        if "Thinking effort level: 0" + END not in prompt or "Fixture request." + END not in prompt:
            raise ValueError("Inkling's pinned template did not render the preflight prompt as expected.")
        runtime_evidence = {
            "architecture": model_class.__name__,
            "model_metadata_sha256": METADATA_PINS,
            "fixture_prompt_tokens": len(tokenizer.encode(prompt, add_special_tokens=False)),
        }

    def load_policy(_config, adapter, adapter_revision):
        options = {"revision": MODEL_REVISION, "token": False, "trust_remote_code": False}
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **options)
        check_tokenizer(tokenizer)
        model_config = AutoConfig.from_pretrained(MODEL_ID, **options)
        if adapter:
            peft_config = PeftConfig.from_pretrained(adapter, revision=adapter_revision, token=False)
            if (
                peft_config.base_model_name_or_path != MODEL_ID
                or peft_config.revision not in (None, MODEL_REVISION)
                or peft_config.peft_type != "LORA"
            ):
                raise ValueError("The adapter is not LoRA for the pinned Inkling-2-Mini base.")
        attention = apply_family_patches(model_config, DECODING["attention"])
        model = auto_load_model(
            MODEL_ID,
            **options,
            config=model_config,
            dtype=torch.bfloat16,
            attn_implementation=attention,
            device_map="cpu",
        ).to("cuda")
        finalize_loaded_model(model)
        if adapter:
            model = PeftModel.from_pretrained(
                model, adapter, revision=adapter_revision, is_trainable=False, token=False
            )
        model.eval()

        def generate(messages):
            rendered = render_prompt(tokenizer, messages)
            inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                tokens = model.generate(
                    **inputs,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    max_new_tokens=DECODING["max_new_tokens"],
                )
            return tokenizer.decode(
                tokens[0, inputs["input_ids"].shape[-1] :],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )

        return generate

    return load_policy, runtime_evidence
