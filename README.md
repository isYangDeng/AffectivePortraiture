# Affective Portraiture

AffectivePortraiture is the official inference implementation for *Affective Portraiture: Emotionally Expressive Portrait Stylisation*, accepted by IEEE Transactions on Visualization and Computer Graphics (TVCG).

Given a reference portrait and a target emotion, the EPIC pipeline generates a stylised portrait with separate conditioning for facial identity and emotional expression.

## Download AffectArt

The AffectArt training and validation dataset contains 1,171 paired portraits, the target emotions and descriptions, and the original splits. Download it from Hugging Face using an account with access to the dataset. [AffectArt on Hugging Face](https://huggingface.co/datasets/isYang66/AffectArt)

```bash
huggingface-cli download isYang66/AffectArt --repo-type dataset --local-dir AffectArt
```

## Installation

Use Python 3.11 on Linux with an NVIDIA GPU that supports native bfloat16. The pipeline loads FLUX.1 [dev] and InfuseNet in bfloat16 on one GPU. Use an 80 GB GPU for the reference configuration and allow roughly 48 GB of disk space for the models.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.4 Cython
python -m pip install --no-build-isolation --no-deps insightface==0.7.3
python -m pip install -r requirements.txt
```

InsightFace builds from source and needs a C++ compiler and Python development headers. Its face detector runs on the CPU through ONNX Runtime.

## Model preparation

Place the AffectivePortraiture checkpoint at `checkpoints/affective_portraiture.safetensors` or pass its location with `--checkpoint`. It contains the trained emotion-conditioning layers and fine-tuned CLIP vision parameters in their original float32 precision (1.24 GB, 403 tensors). The Git repository excludes the checkpoint and third-party weights.

Download the [AffectivePortraiture inference checkpoint](https://huggingface.co/isYang66/AffectivePortraiture/resolve/5877137b27a682d8a22edc679d8409cba4726f55/affective_portraiture.safetensors) from the public Hugging Face model repository.

```bash
huggingface-cli download isYang66/AffectivePortraiture affective_portraiture.safetensors \
  --revision 5877137b27a682d8a22edc679d8409cba4726f55 --local-dir checkpoints
```

The SHA-256 of `affective_portraiture.safetensors` is `d792cb5f1d4c8df019e32650f89e9d971750f568f9d9c9f6765fd9852bb75ea9`.

Download the following files from their official sources. Keep each model's internal directory structure under `models/`, or point `--models-dir` to another directory with the same structure.

| Model | Destination under `models/` | Required files |
| --- | --- | --- |
| [Black Forest Labs FLUX.1 dev](https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/0ef5fff789c832c5c7f4e127f94c8b54bbcced44) | `FLUX.1-dev/` | `model_index.json` and the complete `scheduler/`, `text_encoder/`, `text_encoder_2/`, `tokenizer/`, `tokenizer_2/`, `transformer/` and `vae/` folders, including all Safetensors shards and their index files |
| [ByteDance InfiniteYou v1.0, aesthetic stage 2](https://huggingface.co/ByteDance/InfiniteYou/tree/fcaf3a938b2bce2a38ed88491a648eb771ea3376/infu_flux_v1.0/aes_stage2) | `InfiniteYou/infu_flux_v1.0/aes_stage2/` | `image_proj_model.bin` and `InfuseNetModel/` with its `config.json`, `diffusion_pytorch_model.safetensors.index.json` and both `diffusion_pytorch_model-0000*-of-00002.safetensors` shards |
| [InsightFace antelopev2 SCRFD-10G detector, from ByteDance's InfiniteYou release](https://huggingface.co/ByteDance/InfiniteYou/blob/a9cf44d6c33da4ac09a47e17005a61de2b79e643/supports/insightface/models/antelopev2/scrfd_10g_bnkps.onnx) | `InfiniteYou/supports/insightface/models/antelopev2/` | `scrfd_10g_bnkps.onnx` |
| [FaceXLib ArcFace IR-SE50, v0.1.0](https://github.com/xinntao/facexlib/releases/download/v0.1.0/recognition_arcface_ir_se50.pth) | `facexlib/` | `recognition_arcface_ir_se50.pth` |
| [DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be) | `distilbert-base-uncased/` | `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt` |
| [OpenAI CLIP ViT-L/14 configuration](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) | `clip-vit-large-patch14/` | `config.json`, `preprocessor_config.json` |

Request access on the [FLUX.1 [dev] model page](https://huggingface.co/black-forest-labs/FLUX.1-dev), then sign in with `huggingface-cli login`. The following commands download the required files from the revisions above.

```bash
huggingface-cli download black-forest-labs/FLUX.1-dev \
  --revision 0ef5fff789c832c5c7f4e127f94c8b54bbcced44 \
  --include model_index.json 'scheduler/*' 'text_encoder/*' 'text_encoder_2/*' \
    'tokenizer/*' 'tokenizer_2/*' 'transformer/*' 'vae/*' --local-dir models/FLUX.1-dev

huggingface-cli download ByteDance/InfiniteYou \
  --revision fcaf3a938b2bce2a38ed88491a648eb771ea3376 \
  --include 'infu_flux_v1.0/aes_stage2/InfuseNetModel/*' \
    'infu_flux_v1.0/aes_stage2/image_proj_model.bin' --local-dir models/InfiniteYou

huggingface-cli download ByteDance/InfiniteYou \
  supports/insightface/models/antelopev2/scrfd_10g_bnkps.onnx \
  --revision a9cf44d6c33da4ac09a47e17005a61de2b79e643 --local-dir models/InfiniteYou

huggingface-cli download distilbert/distilbert-base-uncased \
  config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt \
  --revision 12040accade4e8a0f71eabdb258fecc2e7e948be --local-dir models/distilbert-base-uncased

huggingface-cli download openai/clip-vit-large-patch14 \
  config.json preprocessor_config.json \
  --revision 32bd64288804d66eefd0ccbe215aa642df71cc41 --local-dir models/clip-vit-large-patch14

mkdir -p models/facexlib
curl --fail --location \
  https://github.com/xinntao/facexlib/releases/download/v0.1.0/recognition_arcface_ir_se50.pth \
  --output models/facexlib/recognition_arcface_ir_se50.pth
```

The model providers set their own terms. See the [FLUX.1 [dev] licence](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/0ef5fff789c832c5c7f4e127f94c8b54bbcced44/LICENSE.md), [InfiniteYou model licence](https://huggingface.co/ByteDance/InfiniteYou/blob/fcaf3a938b2bce2a38ed88491a648eb771ea3376/LICENSE) and [InsightFace model terms](https://github.com/deepinsight/insightface#license).

## Inference on your own portraits

Use a portrait with a clearly visible face and choose the emotion you want the result to evoke. AntelopeV2 estimates the apparent age and gender of the largest face. OpenAI uses those attributes and the target emotion to write an art description. The portrait stays local. The description conditions both the emotion encoder and FLUX, alongside the target label in the emotion encoder.

Supported emotions are **amusement**, **anger**, **awe**, **contentment**, **disgust**, **excitement**, **fear** and **sadness**.

Install the OpenAI Python SDK for this step and set `OPENAI_API_KEY` in your environment. Download the additional [AntelopeV2 age and gender model](https://huggingface.co/ByteDance/InfiniteYou/blob/a9cf44d6c33da4ac09a47e17005a61de2b79e643/supports/insightface/models/antelopev2/genderage.onnx).

```bash
python -m pip install "openai>=1.66.3,<3"
huggingface-cli download ByteDance/InfiniteYou \
  supports/insightface/models/antelopev2/genderage.onnx \
  --revision a9cf44d6c33da4ac09a47e17005a61de2b79e643 --local-dir models/InfiniteYou
```

The additional file goes in `models/InfiniteYou/supports/insightface/models/antelopev2/genderage.onnx` beside `scrfd_10g_bnkps.onnx`. Prompt generation runs on CPU and uses only these two model files.

Set `portrait` to your image path and `emotion` to your target emotion. The first command generates the description and the second uses it to stylise the portrait.

```bash
portrait=portrait.jpg
emotion=awe
prompt=$(python generate_prompt.py --portrait "$portrait" --emotion "$emotion") &&
  python inference.py --portrait "$portrait" --emotion "$emotion" \
    --prompt "$prompt" --output outputs/awe.png --seed 1234
```

The default output is 864 × 1152 pixels, with 30 denoising steps, FLUX guidance of 3.5, and InfuseNet conditioning and guidance scales of 1.0.

The default is `gpt-4.1-2025-04-14`, matching the model family named for the main-paper results. OpenAI lists its shutdown for 14 January 2027. Use `--model gpt-6-luna` to select OpenAI's replacement. Save the generated description and pass it back with `--prompt` to rerun the same conditioning. The inference seed controls image sampling. [OpenAI deprecation schedule](https://developers.openai.com/api/docs/deprecations)

### Use a different LLM or facial encoder

Any LLM that can produce an English art description can replace OpenAI in the prompt-generation step. Give it the estimated age, estimated gender and target emotion, ask it to return a concise portrait description, then pass that text to `inference.py --prompt` with the same `--emotion`. A local LLM works with this interface too.

Any facial encoder that estimates age and gender from the reference portrait can replace AntelopeV2. A multimodal LLM (MLLM) can also perform this step by reading the portrait and returning the two attributes. Feed those estimates and the target emotion to the prompt-generating LLM. EPIC receives the reference portrait, the resulting description and the emotion label in both workflows.

## Reproduce the Figure 1 inference setup

After installing the dependencies and preparing the models above, run the following command from the repository root.

```bash
python reproduce_figure1.py
```

The script runs the released inference pipeline on all 16 reference portraits and target emotions from Figure 1. It writes one 864 × 1152 PNG per panel to `outputs/figure1/`, with the row and column in each filename. It uses the released checkpoint, 30 denoising steps, seed 1234 and the fixed [GPT-4.1 descriptions](data/prompts.json). After model setup, it runs offline and requires neither training nor an OpenAI account.

The reference portraits and emotion labels match Figure 1. The descriptions were generated anew for this release, so the results can differ from the published portraits. The [replicability note](REPLICABILITY.txt) records the setup for review. [Graphics Replicability Stamp submission requirements](https://www.replicabilitystamp.org/requirements.html)

## Quick-test data

The `data/` directory contains the 16 FFHQ reference photographs from Figure 1 and the fixed prompt records in [`data/prompts.json`](data/prompts.json). These files are provided for a quick inference check. AntelopeV2 estimated the apparent age and gender locally, and OpenAI GPT-4.1 wrote a description from those attributes and the target emotion. For `12483.png`, the description uses the study's gender annotation. The prompt records contain the reference path, target emotion, description and seed for each panel. [FFHQ photograph credits](THIRD_PARTY_NOTICES.md#ffhq-quick-test-photograph-credits)

Run `python reproduce_figure1.py` for the examples with saved descriptions. To start with a new image, follow [Inference on your own portraits](#inference-on-your-own-portraits).

## Reproducibility

The exported tensors match the original checkpoint bit for bit. With the same reference portrait, the standalone emotion encoder matched the original for all eight emotions on CPU and CUDA, using both the default prompt and a custom description. The identity tokens also matched exactly on CPU and CUDA in a comparison that exercised the 320-pixel face-detection fallback.

A full comparison with the original inference code used the same reference portrait, awe prompt, weights and seed 1234. All 30 denoising latents and every decoded RGB pixel matched exactly at 864 × 1152. The comparison ran on an RTX 4070 Ti SUPER with both implementations streaming the unchanged weights to the GPU through the validation harness.

## Attribution

AffectivePortraiture incorporates parts of InfiniteYou, the Diffusers FLUX pipeline and the OpenFlamingo resampler. Their copyright and licence notices appear in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
