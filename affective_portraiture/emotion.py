import torch
from safetensors.torch import load_file
from torch import nn
from torchvision.transforms import functional as TF
from transformers import AutoModel, AutoTokenizer, CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

from affective_portraiture import EMOTIONS


class EmotionEncoder(nn.Module):
    """Fuse the portrait, target emotion and description into four FLUX tokens."""

    def __init__(self, clip, distilbert):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(distilbert, local_files_only=True)
        self.text_encoder = AutoModel.from_pretrained(distilbert, local_files_only=True)
        self.processor = CLIPImageProcessor.from_pretrained(clip, local_files_only=True, use_fast=False)
        vision_config = CLIPVisionConfig.from_pretrained(clip, local_files_only=True)
        self.vision = CLIPVisionModel(vision_config).vision_model
        # APS uses the mean of the patch sequence, so the pooled output is unused.
        self.vision.post_layernorm = nn.Identity()

        self.emo_embeddings = nn.Embedding(len(EMOTIONS), 4)
        self.base = nn.Parameter(torch.empty(4, 768))
        self.student_film = nn.Sequential(
            nn.Linear(1024 + 4 + 768, 192),
            nn.GELU(),
            nn.Linear(192, 4 * 2 * 768),
        )
        self.cross_attn = nn.MultiheadAttention(768, num_heads=8, batch_first=True)
        self.proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 4096))

    @classmethod
    def from_checkpoint(cls, checkpoint, clip, distilbert):
        model = cls(clip, distilbert)
        state = load_file(str(checkpoint))
        missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
        missing = [key for key in missing if not key.startswith("text_encoder.")]
        if missing or unexpected:
            raise ValueError(f"Incompatible APS checkpoint. Missing keys: {missing}. Unexpected keys: {unexpected}.")
        return model.cuda().eval()

    @torch.no_grad()
    def forward(self, portrait, prompt, emotion):
        device = self.base.device
        text_inputs = self.tokenizer(
            [prompt], padding=True, truncation=True, max_length=512, return_tensors="pt",
        ).to(device)
        text = self.text_encoder(**text_inputs).last_hidden_state

        neutral = TF.to_tensor(TF.resize(portrait, (512, 512))).unsqueeze(0).to(device)
        neutral = neutral.to(torch.float32).clamp(0.0, 1.0)
        pixels = self.processor(images=neutral, return_tensors="pt", do_rescale=False).to(device)
        with torch.autocast("cuda", enabled=False):
            vision = self.vision(**pixels).last_hidden_state
        vision = vision.mean(dim=1)
        label = torch.tensor([EMOTIONS.index(emotion)], device=device)
        features = torch.cat((vision, self.emo_embeddings(label), text[:, 0, :]), dim=1)
        gamma, beta = self.student_film(features).view(1, 4, 2, 768).unbind(dim=2)
        tokens = (1 + gamma) * self.base.unsqueeze(0) + beta
        tokens, _ = self.cross_attn(tokens, text, text)
        return self.proj(tokens)
