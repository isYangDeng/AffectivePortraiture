"""Generate an English art description from a portrait and a target emotion."""

import argparse
from contextlib import redirect_stdout
import os
from pathlib import Path
import sys

from affective_portraiture import EMOTIONS

DEFAULT_MODEL = "gpt-4.1-2025-04-14"
INSTRUCTIONS = """You are a painter versed in historical and contemporary art.
Write one English text-to-image prompt for a stylised painting of the given subject.
Preserve the subject's apparent age and gender. Use facial expression, posture, action,
setting and concrete artistic details to evoke the target emotion in the viewer.
Choose a fitting artistic style and use its techniques to convey the emotion.
Vary the composition and style across requests.
Return only the prompt, as a single paragraph of at most 45 words."""


def estimate_attributes(portrait_path, models_dir):
    from PIL import Image

    from affective_portraiture.face import ANTELOPE_DIR, detect_largest_face

    folder = models_dir / ANTELOPE_DIR
    detector = folder / "scrfd_10g_bnkps.onnx"
    attributes = folder / "genderage.onnx"
    for path in (detector, attributes):
        if not path.is_file():
            raise FileNotFoundError(f"Required model file missing: {path}. See README.md.")

    # InsightFace prints model-loading diagnostics. Keep stdout available for the prompt.
    with Image.open(portrait_path) as image, redirect_stdout(sys.stderr):
        bgr, face = detect_largest_face(image.convert("RGB"), detector)
        from insightface.model_zoo import get_model

        estimator = get_model(str(attributes), providers=["CPUExecutionProvider"])
        gender_code, age = estimator.get(bgr, face)
    return age, {0: "female", 1: "male"}.get(gender_code, "unknown")


def request_prompt(client, model, age, gender, emotion):
    response = client.responses.create(
        model=model,
        instructions=INSTRUCTIONS,
        input=f"Apparent age: {age}\nEstimated gender: {gender}\nEmotion to express: {emotion}",
        max_output_tokens=768,
        store=False,
    )
    prompt = " ".join(response.output_text.strip().split())
    if not prompt:
        raise ValueError("OpenAI returned no art description.")
    if len(prompt.split()) > 45:
        raise ValueError("OpenAI returned a description longer than 45 words. Please retry.")
    return prompt


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portrait", required=True, type=Path, help="Path to the reference portrait")
    parser.add_argument("--emotion", required=True, type=str.lower, choices=EMOTIONS)
    parser.add_argument("--models-dir", type=Path, default=root / "models")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenAI model ID (default: {DEFAULT_MODEL})")
    args = parser.parse_args()

    if not args.portrait.is_file():
        parser.error(f"File not found: {args.portrait}")
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set the OPENAI_API_KEY environment variable before generating a prompt.")
    try:
        from openai import APIError, OpenAI
    except ImportError:
        parser.error("Install the OpenAI Python SDK as described in README.md.")

    try:
        age, gender = estimate_attributes(args.portrait, args.models_dir)
        with OpenAI(timeout=60) as client:
            prompt = request_prompt(client, args.model, age, gender, args.emotion)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        detail = f"HTTP {status}" if status else type(exc).__name__
        parser.exit(1, f"{parser.prog}: OpenAI request failed ({detail}). Check your API key and model access.\n")
    print(prompt)


if __name__ == "__main__":
    main()
