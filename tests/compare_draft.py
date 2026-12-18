"""Check the Q6_K sampler and saved context with DSpark enabled and disabled."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def run(args, draft, limit, prompts):
    env = os.environ.copy()
    env.pop("MINI_DSPARK", None)
    if draft:
        env["MINI_DSPARK"] = str(args.draft.resolve())
    command = [args.binary.resolve(), "--model", args.model.resolve(), "--threads", "4",
               "--context", "32000", "--seed", "2026", "--max-tokens", str(limit)]
    for prompt in prompts:
        command.extend(["--prompt", prompt])
    label = "DSpark" if draft else "Q6_K"
    print(f"{label}, {limit} tokens per reply", flush=True)
    result = subprocess.run(command, env=env, capture_output=True, check=True)
    sys.stderr.buffer.write(result.stderr)
    if not result.stdout or b"DSpark unavailable" in result.stderr:
        raise RuntimeError(f"{label} did not run as requested")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/CPM3ngine-bench"))
    parser.add_argument("--model", type=Path, required=True, help="MiniCPM5-15B-A2.5B Q6_K GGUF")
    parser.add_argument("--draft", type=Path, required=True, help="MiniCPM5 DSpark GGUF")
    args = parser.parse_args()
    if not args.draft.is_file():
        parser.error("DSpark GGUF missing")
    prompts = ["Explain how the Linux page cache works.",
               "Écris une courte histoire sur une île en hiver.",
               "Write a C function that reverses a linked list and explain it."]
    for limit, questions in [(64, prompts), (7, prompts[::-1]), (128, prompts[2:])]:
        reference = run(args, False, limit, questions)
        candidate = run(args, True, limit, questions)
        if reference != candidate:
            raise RuntimeError(f"Different output at limit {limit}")
        print(f"Identical output ({len(reference)} bytes)", flush=True)


if __name__ == "__main__":
    main()
