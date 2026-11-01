"""Create a binary nose mask: 1 for nose pixels, 0 everywhere else."""

import argparse
from pathlib import Path

import torch

if __package__:
    from .segmentation_utils import (
        get_segmentation_mask, load_segmentation_models, save_segmentation_mask,
    )
else:
    from segmentation_utils import (
        get_segmentation_mask, load_segmentation_models, save_segmentation_mask,
    )


def main(argv=None):
    """Return a CPU uint8 tensor [height, width] containing only 0 and 1."""
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument('--image', type=Path,
                           help='Image to segment; defaults to the first test image.')
    arguments.add_argument('--output', type=Path,
                           help='Optionally save the binary mask to a .pt file.')
    args = arguments.parse_args(argv)

    image_path = args.image
    if image_path is None:
        folder = Path(__file__).resolve().parents[2] / 'data' / 'segmentation_test'
        extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
        images = sorted(path for path in folder.iterdir()
                        if path.is_file() and path.suffix.lower() in extensions)
        if not images:
            raise FileNotFoundError(f'No test images found in {folder}')
        image_path = images[0]

    detector, parser = load_segmentation_models()
    # Resolve the nose class from the model instead of hardcoding its ID.
    nose_id = list(parser.label_names).index('nose')
    labels = get_segmentation_mask(image_path, detector, parser)
    mask = (labels == nose_id).to(dtype=torch.uint8)
    if args.output is not None:
        save_segmentation_mask(mask, args.output)
    return mask


if __name__ == '__main__':
    mask = main()
    print(mask)
