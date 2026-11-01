"""Extract the segmentation-mask tensor for one test image; optionally save it."""

import argparse
from pathlib import Path

if __package__:
    from .segmentation_utils import (
        get_segmentation_mask, load_segmentation_models,
        save_segmentation_mask,
    )
else:
    from segmentation_utils import (
        get_segmentation_mask, load_segmentation_models,
        save_segmentation_mask,
    )


def main(argv=None):
    """Return the mask tensor; save it only when --output is provided."""
    root = Path(__file__).resolve().parents[2]
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument('--image', type=Path, help='Image to segment; defaults to the first test image.')
    arguments.add_argument('--output', type=Path, help='Save the mask to this .pt file; omitted by default.')
    args = arguments.parse_args(argv)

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
    if args.output is not None:
        save_segmentation_mask(mask, args.output)
    # Continue working with the tensor here, independently of saving it.
    return mask


if __name__ == '__main__':
    mask = main()
    print(mask)