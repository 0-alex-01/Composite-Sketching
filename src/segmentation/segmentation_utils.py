"""Reusable helpers for facial segmentation of a single image."""

from pathlib import Path

import facer
import torch


def load_segmentation_models(device=None):
    """Return the detector and parser on the requested or available device."""
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    detector = facer.face_detector('retinaface/mobilenet', device=device)
    parser = facer.face_parser('farl/celebm/448', device=device)
    detector.eval()
    parser.eval()
    return detector, parser


@torch.inference_mode()
def get_segmentation_mask(image_path, detector, parser):
    """Return a CPU int64 tensor [height, width] of parser class IDs.

    Zero denotes background, including when no face is detected. Foreground
    regions of multiple faces are combined; later faces win where they overlap.
    Class IDs follow the order of ``parser.label_names``.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f'Image not found: {image_path}')
    device = next(detector.parameters()).device
    image = facer.hwc2bchw(facer.read_hwc(str(image_path))).to(device=device)
    mask = torch.zeros(image.shape[-2:], dtype=torch.long, device=device)
    faces = detector(image)
    if len(faces['rects']) > 0:
        faces = parser(image, faces)
        for face_mask in faces['seg']['logits'].argmax(dim=1):
            mask = torch.where(face_mask != 0, face_mask, mask)
    return mask.cpu()


def save_segmentation_mask(mask, output_path):
    """Save the tensor to a .pt file without printing it; return the path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mask, output_path)
    return output_path
