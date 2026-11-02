"""Load saved segmentation masks and reuse a pretrained FLUX Fill pipeline."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

MODEL_ID = 'black-forest-labs/FLUX.1-Fill-dev'


def load_image(image):
    """Return an independent, EXIF-oriented RGB PIL image."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return ImageOps.exif_transpose(opened).convert('RGB')
    if not isinstance(image, Image.Image):
        raise TypeError('Erwartet: Bildpfad oder PIL-Bild.')
    return ImageOps.exif_transpose(image).convert('RGB')


def load_inpainting_mask(path, *, class_ids=None, image_size=None):
    """Read a segmentation .pt tensor as an L mask: white means replace.

    Class maps require explicit IDs from the segmentation parser. Without IDs,
    only binary tensors (0/1 or 0/255) are accepted. Never resize silently.
    """
    labels = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(labels, torch.Tensor) or labels.ndim != 2 or not labels.numel():
        raise ValueError('Die Maske muss ein nichtleerer H x W Tensor sein.')
    if labels.is_floating_point() or labels.is_complex():
        raise ValueError('Die Maske muss ganzzahlige Klassen enthalten.')
    if class_ids is None:
        values = set(torch.unique(labels).tolist())
        if not (values <= {0, 1} or values <= {0, 255}):
            raise ValueError('Für Klassenmasken class_ids explizit auswählen.')
        selected = labels != 0
    else:
        ids = list(class_ids)
        if not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError('class_ids muss nichtnegative ganzzahlige IDs enthalten.')
        selected = torch.isin(labels, torch.tensor(ids))
    mask = Image.fromarray(selected.numpy().astype(np.uint8) * 255)
    if image_size is not None and mask.size != image_size:
        raise ValueError('Bild und Maske müssen dieselbe Größe haben.')
    if not selected.any():
        raise ValueError('Die ausgewählte Maske ist leer.')
    return mask


def load_inpainting_pipeline(device=None, *, local_files_only=False):
    """Load FLUX once. First use may download gated Hugging Face weights."""
    from diffusers import FluxFillPipeline

    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    pipeline = FluxFillPipeline.from_pretrained(
        MODEL_ID, torch_dtype=dtype, local_files_only=local_files_only,
    )
    return pipeline.to(device)


class FluxInpainter:
    """Reusable service; construction loads weights, inference opens no windows."""

    def __init__(self, device=None, *, local_files_only=False, pipeline=None):
        self.pipeline = pipeline if pipeline is not None else load_inpainting_pipeline(
            device, local_files_only=local_files_only,
        )

    @torch.inference_mode()
    def inpaint(self, image, mask_path, prompt, *, class_ids=None, seed=42,
                num_inference_steps=50, guidance_scale=30.0):
        """Return an RGB image with original pixels preserved outside the mask."""
        original = load_image(image)
        mask = load_inpainting_mask(mask_path, class_ids=class_ids, image_size=original.size)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Ein nichtleerer Prompt ist erforderlich.')
        if num_inference_steps < 1:
            raise ValueError('Mindestens einen Inferenzschritt auswählen.')
        # FLUX requires multiples of 16; pad instead of distorting the image.
        width, height = original.size
        padded_size = ((width + 15) // 16 * 16, (height + 15) // 16 * 16)
        padded_image = Image.new('RGB', padded_size)
        padded_image.paste(original)
        padded_mask = Image.new('L', padded_size)
        padded_mask.paste(mask)
        result = self.pipeline(
            prompt=prompt, image=padded_image, mask_image=padded_mask,
            width=padded_size[0], height=padded_size[1],
            generator=torch.Generator(device='cpu').manual_seed(seed),
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
        ).images[0]
        if result.size != padded_size:
            raise ValueError('FLUX hat eine unerwartete Bildgröße zurückgegeben.')
        return Image.composite(result.convert('RGB').crop((0, 0, width, height)), original, mask)


def plot_comparison(before, after):
    """Return a figure for the caller to show or save explicitly."""
    import matplotlib.pyplot as plt

    before, after = load_image(before), load_image(after)
    if before.size != after.size:
        raise ValueError('Vorher- und Nachher-Bild müssen dieselbe Größe haben.')
    figure, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    for axis, image, title in zip(axes, (before, after), ('Vorher', 'Nachher')):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis('off')
    return figure
