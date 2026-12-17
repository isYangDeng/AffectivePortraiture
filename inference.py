"""Generate an affective portrait from a reference image and an emotion."""

import argparse
from pathlib import Path

from affective_portraiture import EMOTIONS


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portrait", required=True, type=Path, help="Path to the reference portrait")
    parser.add_argument("--emotion", required=True, type=str.lower, choices=EMOTIONS)
    parser.add_argument("--checkpoint", type=Path, default=root / "checkpoints/affective_portraiture.safetensors")
    parser.add_argument("--output", required=True, type=Path, help="Output image path, including its extension")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--models-dir", type=Path, default=root / "models")
    parser.add_argument("--prompt", help="Optional artist's description for both the encoder and FLUX")
    args = parser.parse_args()

    for path in (args.portrait, args.checkpoint):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if args.output.resolve() in (args.portrait.resolve(), args.checkpoint.resolve()):
        parser.error("--output must differ from the input portrait and checkpoint")

    from PIL import Image

    from affective_portraiture.portrait import stylise

    with Image.open(args.portrait) as source:
        portrait = source.convert("RGB")
    try:
        image = stylise(portrait, args.emotion, args.checkpoint, args.models_dir, args.seed, args.prompt)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
