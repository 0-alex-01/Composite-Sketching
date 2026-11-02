"""Package current helpers and one image/mask pair for a remote Colab kernel."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=root / 'data/segmentation_test/05204.png')
    parser.add_argument('--mask', type=Path, default=root / 'data/segmentation_masks/05204.pt')
    parser.add_argument('--output', type=Path, default=root / 'notebooks/flux_colab_inputs.zip')
    args = parser.parse_args()
    files = [(root / 'src/inpainting/inpainting_utils.py', 'inpainting_utils.py'),
             (args.image, 'input' + args.image.suffix.lower()), (args.mask, 'mask.pt')]
    for path, _ in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, 'w', ZIP_DEFLATED) as archive:
        for path, name in files:
            archive.write(path, name)
    print(args.output)


if __name__ == '__main__':
    main()
