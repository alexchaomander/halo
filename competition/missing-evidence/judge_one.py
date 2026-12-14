"""Single-purpose, single-seed legal-choice evaluation. No training or uploads."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from huggingface_hub import hf_hub_download
from backend import MODEL, label_scores, load_base, sample

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "inputs.json").read_bytes())


def checked(kind, name):
    spec = PINS[kind]
    path = hf_hub_download(repo_id=spec["id"], filename=name, repo_type=kind, token=False)
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != spec["files"][name]:
        raise ValueError("Unexpected bytes for " + name)
    return blob


def score(model, tokenizer, cases, seed):
    prompts = [{k: q[k] for k in ("id", "task", "prompt")} for q in cases]
    scores = label_scores(model, tokenizer, prompts)
    answers = sample(scores, seed)
    return sum(y == q["answer"] for q, y in zip(cases, answers, strict=True))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Pinned base, pinned adapter, or a local retrained adapter directory")
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--cases", type=Path, help="Separate JSON array of labeled items for a fresh evaluation")
    p.add_argument("--stage-only", action="store_true")
    args = p.parse_args()
    if args.cases:
        cases = json.loads(args.cases.read_bytes())
    else:
        cases = json.loads(checked("dataset", "eval.json"))["continuation"]
        if len(cases) != 2400:
            raise ValueError("Unexpected continuation length")
    if not isinstance(cases, list) or not cases or len({q["id"] for q in cases}) != len(cases):
        raise ValueError("Expected nonempty array with unique item IDs")
    with tempfile.TemporaryDirectory() as directory:
        adapter = None
        if args.model == PINS["model"]["id"]:
            adapter = Path(directory)
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                (adapter / name).write_bytes(checked("model", name))
        elif args.model != MODEL:
            adapter = Path(args.model).resolve(strict=True)
            if not all((adapter / n).is_file() for n in ("adapter_config.json", "adapter_model.safetensors")):
                raise ValueError("Expected a local PEFT adapter directory")
        if args.stage_only:
            print("Staged", len(cases), "cases for", args.model, "seed", args.seed)
            return
        model, tokenizer = load_base()
        if adapter is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).eval()
        correct = score(model, tokenizer, cases, args.seed)
        print(json.dumps(dict(model=args.model, seed=args.seed, correct=correct,
                              count=len(cases), accuracy_pct=100 * correct / len(cases),
                              registered_cases=args.cases is None)))


if __name__ == "__main__":
    main()
