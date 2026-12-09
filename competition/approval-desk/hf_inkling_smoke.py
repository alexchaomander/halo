"""Package the pinned Inkling-2-Mini smoke for HF Jobs. Only dry submission is exposed."""

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
PINS = {
    "inkling-smoke.yaml": "99df984367a01c22da05021cb4fe7047ea91a5bf0f30e0e70b3a8ccbed7ca4ef",
    "smoke.jsonl": "018aad4445337dfb14506acf023ec6a63637b5092a8db5d68b55d95fececded6",
    "evaluate_inkling.py": "f315de1a0c8489a97f1b5e1c4cd81670b2cefd3e323942ebe82154eb177e11e1",
    "hf_inkling_worker.py": "9c0f0284bb0298561419b2fda715af76781cca0f029278110c1d38db8654677a",
}
CLI = ["uvx", "--offline", "--from", "huggingface_hub==2.5.0", "hf"]
BOOTSTRAP = """import base64, hashlib, json, os, sys, tempfile, zlib
from pathlib import Path
payload, checksum, mode, *args = sys.argv[1:]
if (mode, len(args)) not in (("job", 0), ("check", 1), ("unpack", 0)):
    raise ValueError("Unknown Inkling worker invocation.")
data = base64.b64decode(payload, validate=True)
if hashlib.sha256(data).hexdigest() != checksum:
    raise ValueError("Bundle digest mismatch.")
bundle = json.loads(zlib.decompress(data))
files = bundle.pop("files")
if files.keys() != {"inkling-smoke.yaml", "smoke.jsonl", "evaluate_inkling.py", "hf_inkling_worker.py"}:
    raise ValueError("Unexpected bundle contents.")
with tempfile.TemporaryDirectory(prefix="inkling-smoke-") as root:
    dest = Path(root) / "competition/approval-desk"
    dest.mkdir(parents=True)
    for name, content in files.items():
        data = content.encode()
        if hashlib.sha256(data).hexdigest() != bundle["input_sha256"][name]:
            raise ValueError("Input digest mismatch.")
        (dest / name).write_bytes(data)
    os.chdir(root)
    sys.path[:0] = [str(dest), "/workspace"]
    os.environ["PYTHONPATH"] = "/workspace"
    from hf_inkling_worker import run_smoke
    bundle["bundle_sha256"] = checksum
    if mode == "unpack":
        result = bundle
    else:
        result = run_smoke(bundle, Path(args[0]) if mode == "check" else None)
    print(json.dumps(result, sort_keys=True))
"""


def build_job(bucket):
    """Allow only the smoke inputs and a single bounded H200 attempt."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", bucket):
        raise ValueError("Expected namespace/private-bucket.")
    files = {}
    for name, pin in PINS.items():
        data = (SOURCE / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != pin:
            raise ValueError(f"Pin mismatch for {name}.")
        files[name] = data.decode()
    bundle = {"image": IMAGE, "input_sha256": PINS, "files": files}
    payload = zlib.compress(json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode(), level=9)
    checksum = hashlib.sha256(payload).hexdigest()
    command = ["python", "-c", BOOTSTRAP, base64.b64encode(payload).decode(), checksum, "job"]
    argv = [
        *CLI,
        "jobs",
        "run",
        "--dry-run",
        "--name",
        "approval-desk-inkling-smoke",
        "--namespace",
        bucket.split("/")[0],
        "--flavor",
        "h200",
        "--timeout",
        "30m",
        "--attempts",
        "1",
        "--volume",
        f"hf://buckets/{bucket}:/outputs:rw",
        IMAGE,
        "--",
        *command,
    ]
    return {
        "schema": "approval-desk.inkling-job.v1",
        "argv": argv,
        "output_bucket": bucket,
        "bundle_sha256": checksum,
        "input_sha256": PINS,
        "image": IMAGE,
    }


def cpu_preflight(spec, metadata):
    """Run the bundled CPU check inside the pinned image, never the job phase."""
    argv = spec["argv"]
    if argv != build_job(spec["output_bucket"])["argv"] or not metadata.is_dir():
        raise ValueError("Expected the pinned bundle and a local metadata directory.")
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        WANDB_MODE="disabled",
    )
    command = [sys.executable, "-B", *argv[argv.index("--") + 2 : -1], "check", str(metadata.resolve())]
    subprocess.run(command, env=env, check=True)


def dry_preflight(spec):
    """Unpack locally and resolve the real CLI spec without Hub access or credentials."""
    argv = spec["argv"]
    if argv != build_job(spec["output_bucket"])["argv"]:
        raise ValueError("Only the exact dry-run command may be checked.")
    with tempfile.TemporaryDirectory() as home:
        env = {
            "PATH": os.environ["PATH"],
            "HOME": os.environ["HOME"],
            "HF_HOME": home,
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "NO_COLOR": "1",
        }
        check = [sys.executable, "-I", "-B", *argv[argv.index("--") + 2 : -1], "unpack"]
        unpacked = json.loads(subprocess.check_output(check, env=env))
        if unpacked != {key: spec[key] for key in ("image", "input_sha256", "bundle_sha256")}:
            raise ValueError("Unpacked identity differs from the staged job.")
        output = subprocess.check_output(argv, env=env, text=True, stderr=subprocess.STDOUT)
        if "(dry run) Job not submitted." not in output or spec["bundle_sha256"] not in output:
            raise ValueError("HF CLI did not confirm this bundle's dry run.")
        resolved = [
            line.strip()
            for line in output.splitlines()
            if line.strip().startswith(
                ("image ", "flavor ", "timeout ", "attempts ", "volumes ", "labels ", "namespace ", "(dry run)")
            )
        ]
        observed = dict(line.split(None, 1) for line in resolved if not line.startswith("("))
        expected = {
            "image": IMAGE,
            "flavor": "h200",
            "timeout": "30m",
            "attempts": "1",
            "volumes": f"hf://buckets/{spec['output_bucket']}:/outputs:rw",
            "labels": "name=approval-desk-inkling-smoke",
            "namespace": spec["output_bucket"].split("/")[0],
        }
        if observed != expected:
            raise ValueError("The resolved Jobs settings differ from the bounded smoke.")
        return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-metadata", type=Path, help="Run the CPU-only bundle check inside the pinned image.")
    mode.add_argument("--preflight", action="store_true", help="Resolve the spec with the cached HF CLI offline.")
    args = parser.parse_args()
    try:
        spec = build_job(args.bucket)
        if args.check_metadata:
            cpu_preflight(spec, args.check_metadata)
            return
        if args.preflight:
            spec["cli_preflight"] = dry_preflight(spec)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
