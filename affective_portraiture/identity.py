# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates.
# Copyright (c) 2023 OpenFlamingo authors.
# SPDX-License-Identifier: Apache-2.0 AND MIT
# The resampler is adapted from InfiniteYou and OpenFlamingo.

import math

import torch
from facexlib.recognition.arcface_arch import Backbone
from torch import nn

from affective_portraiture.face import detect_largest_face


class PerceiverAttention(nn.Module):
    def __init__(self, width, heads=20, head_dim=64):
        super().__init__()
        self.heads = heads
        self.scale = 1 / math.sqrt(math.sqrt(head_dim))
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.to_q = nn.Linear(width, heads * head_dim, bias=False)
        self.to_kv = nn.Linear(width, 2 * heads * head_dim, bias=False)
        self.to_out = nn.Linear(heads * head_dim, width, bias=False)

    def split_heads(self, tokens):
        batch, length, _ = tokens.shape
        return tokens.reshape(batch, length, self.heads, -1).transpose(1, 2)

    def forward(self, features, latents):
        features, latents = self.norm1(features), self.norm2(latents)
        query = self.split_heads(self.to_q(latents))
        key, value = self.to_kv(torch.cat((features, latents), dim=-2)).chunk(2, dim=-1)
        key, value = self.split_heads(key), self.split_heads(value)
        scores = (query * self.scale) @ (key * self.scale).transpose(-2, -1)
        attended = scores.float().softmax(dim=-1).to(scores.dtype) @ value
        return self.to_out(attended.transpose(1, 2).reshape(*latents.shape[:2], -1))


class IdentityResampler(nn.Module):
    def __init__(self):
        super().__init__()
        width = 1280
        self.latents = nn.Parameter(torch.randn(1, 8, width) / width**0.5)
        self.proj_in = nn.Linear(512, width)
        self.proj_out = nn.Linear(width, 4096)
        self.norm_out = nn.LayerNorm(4096)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                PerceiverAttention(width),
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, 4 * width, bias=False),
                    nn.GELU(),
                    nn.Linear(4 * width, width, bias=False),
                ),
            ]) for _ in range(4)
        ])

    def forward(self, features):
        latents = self.latents.repeat(features.shape[0], 1, 1)
        features = self.proj_in(features)
        for attention, feed_forward in self.layers:
            latents = attention(features, latents) + latents
            latents = feed_forward(latents) + latents
        return self.norm_out(self.proj_out(latents))


@torch.no_grad()
def encode_identity(portrait, detector_weights, recognition_weights, projection_weights):
    """Use the largest detected face to produce eight InfuseNet tokens."""
    bgr, face = detect_largest_face(portrait, detector_weights)
    from insightface.utils import face_align

    aligned = face_align.norm_crop(bgr, landmark=face.kps, image_size=112)
    pixels = torch.from_numpy(aligned).unsqueeze(0).permute(0, 3, 1, 2) / 255.0
    pixels = (2 * pixels - 1).cuda().contiguous()

    recogniser = Backbone(num_layers=50, drop_ratio=0.6, mode="ir_se")
    recogniser.load_state_dict(torch.load(recognition_weights, map_location="cpu", weights_only=True))
    embedding = recogniser.cuda().eval()(pixels)[0].reshape(1, 1, 512).to(torch.bfloat16)
    del recogniser

    resampler = IdentityResampler()
    state = torch.load(projection_weights, map_location="cpu", weights_only=True)
    resampler.load_state_dict(state["image_proj"])
    return resampler.to(device="cuda", dtype=torch.bfloat16).eval()(embedding)
