"""Generate the Figure 1 portraits from fixed reference images and prompts."""

import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    data = root / "data"
    output = root / "outputs" / "figure1"
    settings = json.loads((data / "prompts.json").read_text(encoding="utf-8"))

    for case in settings:
        print(f"{case['panel']} · {case['emotion']}", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(root / "inference.py"),
                "--portrait", str(data / case["portrait"]),
                "--emotion", case["emotion"],
                "--prompt", case["prompt"],
                "--seed", str(case["seed"]),
                "--output", str(output / case["output"]),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
