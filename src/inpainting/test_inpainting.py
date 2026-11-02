"""Apply pretrained FLUX Fill to one image and its saved segmentation mask."""

import argparse
from pathlib import Path

from .inpainting_utils import FluxInpainter, load_image, load_inpainting_mask, plot_comparison


def main(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=root / 'data/segmentation_test/05204.png')
    parser.add_argument('--mask', type=Path, help='Default: data/segmentation_masks/<image stem>.pt')
    parser.add_argument('--class-ids', type=int, nargs='+', help='Required for class maps; omit for binary masks.')
    parser.add_argument('--prompt', required=True, help='Describe the desired edit, preferably in English.')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--output', type=Path, default=root / 'data/inpainting_results')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args(argv)

    image = load_image(args.image)
    mask_path = args.mask or root / 'data/segmentation_masks' / f'{args.image.stem}.pt'
    # Validate before downloading/loading the model.
    load_inpainting_mask(mask_path, class_ids=args.class_ids, image_size=image.size)
    inpainter = FluxInpainter(args.device, local_files_only=args.local_files_only)
    result = inpainter.inpaint(image, mask_path, args.prompt, class_ids=args.class_ids,
                               seed=args.seed, num_inference_steps=args.steps)
    args.output.mkdir(parents=True, exist_ok=True)
    result.save(args.output / f'{args.image.stem}_after.png')
    figure = plot_comparison(image, result)
    figure.savefig(args.output / f'{args.image.stem}_comparison.png', dpi=150)
    import matplotlib.pyplot as plt
    if args.show:
        plt.show()
    plt.close(figure)
    return result


if __name__ == '__main__':
    main()
