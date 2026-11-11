"""Reusable FLUX.1 Kontext editing, without an inpainting mask or compositing."""

import math

import torch

from src.inpainting.inpainting_utils import load_image, plot_comparison

MODEL_ID = 'black-forest-labs/FLUX.1-Kontext-dev'


def load_kontext_pipeline(device=None, *, local_files_only=False, token=None,
                          cpu_offload=False):
    """Load weights separately from Diffusers; optionally reuse the HF cache only.

    This is the unquantized loader. For limited VRAM use the notebook's separate
    NF4 text/image loading phases and inject the resulting pipeline instead.
    """
    from diffusers import FluxKontextPipeline

    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if cpu_offload and device.type != 'cuda':
        raise ValueError('CPU-Offloading benötigt eine CUDA-GPU.')
    dtype = torch.float32
    if device.type == 'cuda':
        with torch.cuda.device(device):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipeline = FluxKontextPipeline.from_pretrained(
        MODEL_ID, torch_dtype=dtype, local_files_only=local_files_only, token=token,
    )
    pipeline.vae.enable_tiling()
    pipeline.vae.enable_slicing()
    if cpu_offload:
        pipeline.enable_model_cpu_offload(gpu_id=device.index or 0)
        return pipeline
    return pipeline.to(device)


class FluxKontextEditor:
    """Load once, edit repeatedly, return the raw RGB output without saving it."""

    def __init__(self, device=None, *, local_files_only=False, token=None,
                 cpu_offload=False, pipeline=None):
        self.pipeline = pipeline if pipeline is not None else load_kontext_pipeline(
            device, local_files_only=local_files_only, token=token,
            cpu_offload=cpu_offload,
        )

    @torch.inference_mode()
    def edit(self, image, prompt=None, *, seed=42, num_inference_steps=50,
             guidance_scale=2.5, max_sequence_length=256, prompt_embeds=None,
             pooled_prompt_embeds=None):
        """Keep the supplied working resolution; reject implicit size changes.

        Both dimensions must be multiples of 16. The diagnostic notebook prepares
        the image using the same resize rule as Fill. `_auto_resize=False` is
        specific to the pinned Diffusers version: otherwise Kontext can upscale
        the conditioning image to its preferred ~1MP resolution internally.
        Precomputed embeddings must already be on the pipeline execution device.
        """
        original = load_image(image)
        width, height = original.size
        if width % 16 or height % 16:
            raise ValueError('Arbeitsbild: Breite und Höhe müssen Vielfache von 16 sein.')
        has_embeddings = prompt_embeds is not None or pooled_prompt_embeds is not None
        if has_embeddings:
            if prompt is not None or prompt_embeds is None or pooled_prompt_embeds is None:
                raise ValueError('Entweder Prompt oder beide Embedding-Tensoren übergeben.')
            conditioning = dict(prompt_embeds=prompt_embeds,
                                pooled_prompt_embeds=pooled_prompt_embeds)
        else:
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError('Ein nichtleerer Prompt ist erforderlich.')
            conditioning = dict(prompt=prompt)
        if type(num_inference_steps) is not int or num_inference_steps < 1:
            raise ValueError('Mindestens einen ganzzahligen Inferenzschritt auswählen.')
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError('Guidance muss endlich und nichtnegativ sein.')
        if type(max_sequence_length) is not int or not 1 <= max_sequence_length <= 512:
            raise ValueError('max_sequence_length muss zwischen 1 und 512 liegen.')
        result = self.pipeline(
            image=original, width=width, height=height,
            _auto_resize=False, max_area=width * height,
            generator=torch.Generator(device='cpu').manual_seed(seed),
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
            max_sequence_length=max_sequence_length, **conditioning,
        ).images[0]
        if result.size != original.size:
            raise ValueError('Kontext hat eine unerwartete Bildgröße zurückgegeben.')
        return result.convert('RGB')
