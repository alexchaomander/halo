"""Rebuild the registered authored corpus without protected evaluation inputs."""

import argparse
import json
import sys
from pathlib import Path

from approval_eval import parse_suite
from build_corpus import PROTOCOL_SHA, compile_rows, local_tokenizer
from rollout_compiler import MAX_SUITE_BYTES, digest, encode, publish_output, read_bytes
from training_cases import training_suite
from verify_inkling_sft import INPUTS
from verify_protocol import LOCK, verify_protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="Directory with the four pinned tokenizer files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh directory outside the checkout.")
    args = parser.parse_args()
    try:
        lock = json.loads(read_bytes(LOCK, MAX_SUITE_BYTES, PROTOCOL_SHA))
        verify_protocol(lock, None)
        suite = parse_suite(encode(training_suite()))
        files, _ = compile_rows(suite, b"", local_tokenizer(args.metadata))
        training = files["training.jsonl"]
        pin = digest(training)
        if pin != INPUTS["training.jsonl"]:
            raise ValueError("Rebuilt corpus differs from the registered training file.")
        publish_output(args.output_dir, {"training.jsonl": training})
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps({"training_sha256": pin, "rows": len(training.splitlines())}) + "\n")


if __name__ == "__main__":
    main()
