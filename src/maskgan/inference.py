"""Modern inference wrapper around the unchanged official generator architecture."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from .labels import validate_labels
from .original.networks import GlobalGenerator, get_norm_layer


def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare_image(path):
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert('RGB')
    if image.width != image.height:
        raise ValueError('Für diesen Versuch quadratische, ausgerichtete Porträts verwenden.')
    image = image.resize((512, 512), Image.Resampling.BICUBIC)
    tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()[None] / 127.5 - 1
    return image, tensor


class MaskGAN:
    def __init__(self, checkpoint, device='cpu'):
        self.device = torch.device(device)
        self.checkpoint = Path(checkpoint)
        # Match MaskGAN_demo/options/base_options.py exactly.
        self.netG = GlobalGenerator(19, 3, ngf=64, n_downsampling=4,
                                   n_blocks=4, norm_layer=get_norm_layer('instance'))
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        # No partial loading or silent key/shape repair: a mismatch invalidates the test.
        self.netG.load_state_dict(state, strict=True)
        self.netG.to(self.device).eval()

    @torch.inference_mode()
    def inference(self, target_mask, original_mask, original_image):
        masks = []
        for labels in (target_mask, original_mask):
            labels = validate_labels(labels)
            if labels.shape != (512, 512):
                raise ValueError('MaskGAN-Masken müssen 512 × 512 Pixel groß sein.')
            ids = torch.as_tensor(labels.astype(np.int64), device=self.device)
            masks.append(F.one_hot(ids, num_classes=19).permute(2, 0, 1)[None].float())
        if original_image.shape != (1, 3, 512, 512) or not torch.isfinite(original_image).all():
            raise ValueError('Bildtensor muss endliches RGB [1,3,512,512] sein.')
        if original_image.min() < -1 or original_image.max() > 1:
            raise ValueError('Bildtensor muss auf [-1,1] normiert sein.')
        output = self.netG(masks[0], masks[1], original_image.to(self.device))
        if output.shape != (1, 3, 512, 512) or not torch.isfinite(output).all():
            raise RuntimeError('Ungültige Modell-Ausgabe.')
        return output


def output_image(output):
    # Match official demo's uint8 truncation, with explicit range clipping.
    pixels = ((output[0].detach().cpu().permute(1, 2, 0) + 1) * 127.5).clamp(0, 255)
    return Image.fromarray(pixels.numpy().astype(np.uint8))
