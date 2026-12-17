# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates.
# Copyright (c) 2024 Black Forest Labs, The HuggingFace Team and The InstantX Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from InfiniteYou's FLUX pipeline for portrait and emotion conditioning.

import numpy as np
import torch
from diffusers import FluxControlNetPipeline
from diffusers.pipelines.flux.pipeline_flux_controlnet import calculate_shift
from PIL import Image


class PortraitDiffusion(FluxControlNetPipeline):
    """Denoise with identity tokens in InfuseNet and emotion tokens in FLUX."""

    @torch.no_grad()
    def generate(self, prompt, identity, emotion, seed):
        width, height, steps = 864, 1152, 30
        device = self._execution_device
        dtype = self.transformer.dtype
        with torch.autocast("cuda", enabled=False):
            text, pooled, text_ids = self.encode_prompt(
                prompt=[prompt], prompt_2=None, device=device, max_sequence_length=512,
            )
        text, pooled = text.to(dtype), pooled.to(dtype)
        _, _, identity_ids = self.encode_prompt(
            prompt=[prompt], prompt_2=None, prompt_embeds=identity,
            pooled_prompt_embeds=pooled, device=device, max_sequence_length=512,
        )

        # The original seed covers both the blank control image and the initial noise.
        torch.manual_seed(seed)
        control = self.prepare_image(
            image=Image.new("RGB", (width, height)), width=width, height=height,
            batch_size=1, num_images_per_prompt=1, device=device, dtype=self.vae.dtype,
        )
        height, width = control.shape[-2:]
        channels = self.transformer.config.in_channels // 4
        control = self.vae.encode(control).latent_dist.sample()
        control = (control - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        control = self._pack_latents(control, 1, channels, *control.shape[-2:])
        latents, image_ids = self.prepare_latents(
            1, channels, height, width, dtype, device, None, None,
        )

        config = self.scheduler.config
        mu = calculate_shift(
            latents.shape[1], config.base_image_seq_len, config.max_image_seq_len,
            config.base_shift, config.max_shift,
        )
        self.scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), device=device, mu=mu)
        text = torch.cat((text, emotion.to(dtype)), dim=1)
        emotion_ids = text_ids.new_full((emotion.shape[1], 3), -1)
        text_ids = torch.cat((text_ids, emotion_ids), dim=0)
        identity_guidance = torch.tensor([1.0], device=device)
        text_guidance = torch.tensor([3.5], device=device)

        for t in self.progress_bar(self.scheduler.timesteps):
            timestep = t.expand(1).to(latents.dtype) / 1000
            blocks, single_blocks = self.controlnet(
                hidden_states=latents,
                controlnet_cond=control,
                controlnet_mode=None,
                conditioning_scale=1.0,
                timestep=timestep,
                guidance=identity_guidance,
                pooled_projections=pooled,
                encoder_hidden_states=identity,
                txt_ids=identity_ids,
                img_ids=image_ids,
                joint_attention_kwargs=None,
                return_dict=False,
            )
            noise = self.transformer(
                hidden_states=latents,
                timestep=timestep,
                guidance=text_guidance,
                pooled_projections=pooled,
                encoder_hidden_states=text,
                controlnet_block_samples=blocks,
                controlnet_single_block_samples=single_blocks,
                txt_ids=text_ids,
                img_ids=image_ids,
                joint_attention_kwargs=None,
                controlnet_blocks_repeat=False,
                return_dict=False,
            )[0]
            latents = self.scheduler.step(noise, t, latents, return_dict=False)[0]

        latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
        latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        image = self.vae.decode(latents, return_dict=False)[0]
        return self.image_processor.postprocess(image, output_type="pil")[0]
