import torch
from diffusers import FluxControlNetModel

from affective_portraiture.diffusion import PortraitDiffusion
from affective_portraiture.emotion import EmotionEncoder
from affective_portraiture.face import ANTELOPE_DIR
from affective_portraiture.identity import encode_identity


@torch.no_grad()
def stylise(portrait, emotion, checkpoint, models, seed=1234, prompt=None):
    """Generate an identity-preserving stylised portrait from a PIL RGB image."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Inference requires an NVIDIA CUDA GPU with native bfloat16 support.")
    if prompt is None:
        prompt = f"Create a portrait that elicits feelings of {emotion} in the viewer."

    flux = models / "FLUX.1-dev"
    clip = models / "clip-vit-large-patch14"
    distilbert = models / "distilbert-base-uncased"
    infiniteyou = models / "InfiniteYou"
    infusenet = infiniteyou / "infu_flux_v1.0/aes_stage2/InfuseNetModel"
    projection = infusenet.parent / "image_proj_model.bin"
    detector = models / ANTELOPE_DIR / "scrfd_10g_bnkps.onnx"
    arcface = models / "facexlib/recognition_arcface_ir_se50.pth"

    for path in (
        flux / "model_index.json", infusenet / "config.json", projection,
        detector, arcface,
        clip / "config.json", clip / "preprocessor_config.json",
        distilbert / "config.json", distilbert / "model.safetensors",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required model file missing: {path}. See Model preparation in README.md.")

    identity = encode_identity(portrait, detector, arcface, projection)
    encoder = EmotionEncoder.from_checkpoint(checkpoint, clip, distilbert)
    tokens = encoder(portrait, prompt, emotion)
    del encoder
    torch.cuda.empty_cache()
    controlnet = FluxControlNetModel.from_pretrained(
        infusenet, torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True,
    )
    diffusion = PortraitDiffusion.from_pretrained(
        flux, controlnet=controlnet, torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True,
    ).to("cuda", torch.bfloat16)
    return diffusion.generate(prompt, identity, tokens, seed)
