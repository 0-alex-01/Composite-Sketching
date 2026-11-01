"""Extract and save the segmentation-mask tensor for one test image."""

import argparse
from pathlib import Path

import torch

if __package__:
    from .segmentation_utils import get_segmentation_mask, load_segmentation_models
else:
    from segmentation_utils import get_segmentation_mask, load_segmentation_models


def main():
    root = Path(__file__).resolve().parents[2]
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument('--image', type=Path, help='Image to segment; defaults to the first test image.')
    arguments.add_argument('--output', type=Path, help='Destination .pt file for the mask tensor.')
    args = arguments.parse_args()

    image_path = args.image
    if image_path is None:
        folder = root / 'data' / 'segmentation_test'
        extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
        images = sorted(path for path in folder.iterdir()
                        if path.is_file() and path.suffix.lower() in extensions)
        if not images:
            raise FileNotFoundError(f'No test images found in {folder}')
        image_path = images[0]

    detector, parser = load_segmentation_models()
    mask = get_segmentation_mask(image_path, detector, parser)
    output = args.output or root / 'data' / 'segmentation_masks' / f'{image_path.stem}.pt'
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mask, output)
    print(f'Image: {image_path}')
    print(f'Mask: shape={tuple(mask.shape)}, dtype={mask.dtype}')
    print(mask)
    print(f'Class IDs present: {mask.unique().tolist()}')
    print(f'Class names (ID order): {parser.label_names}')
    print(f'Saved tensor: {output}')
    return mask


if __name__ == '__main__':
    main()
