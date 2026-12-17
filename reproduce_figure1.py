"""Generate the Figure 1 portraits from fixed reference images and prompts."""

import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    quick_test = root / "data" / "quick_test"
    output = root / "outputs" / "figure1"
    inputs = json.loads((quick_test / "manifest.json").read_text(encoding="utf-8"))
    settings = json.loads((quick_test / "figure1_prompts.json").read_text(encoding="utf-8"))

    for reference, case in zip(inputs, settings, strict=True):
        if any(reference[key] != case[key] for key in ("panel", "portrait", "emotion")):
            raise ValueError(f"Figure 1 inputs and prompts disagree at {reference['panel']}.")

    for case in settings:
        print(f"{case['panel']} · {case['emotion']}", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(root / "inference.py"),
                "--portrait", str(quick_test / case["portrait"]),
                "--emotion", case["emotion"],
                "--prompt", case["prompt"],
                "--seed", str(case["seed"]),
                "--output", str(output / case["output"]),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
