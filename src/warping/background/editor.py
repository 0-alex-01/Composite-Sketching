"""Manually record background or neighboring-feature protection polygons."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageOps
from ..common.artifacts import run_path
from ..common.editor import fingerprint
from .protection import select_polygons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--select', type=int, default=1, metavar='ANZAHL')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        if args.select < 1:
            raise ValueError('--select muss mindestens 1 sein.')
        with Image.open(args.image) as opened:
            image = ImageOps.exif_transpose(opened).convert('RGB')
        polygons = select_polygons(image, args.select)
        folder = run_path(args.output, 'background', args.image)
        folder.mkdir(parents=True, exist_ok=False)
        recipe = dict(schema_version=1, feature='background', image=str(args.image.resolve()),
                      image_size=list(image.size), image_sha256=fingerprint(image),
                      protected_polygons=polygons, annotation_source='manual')
        image.save(folder/'original.png')
        path = folder/'protection.json'
        path.write_text(json.dumps(recipe, indent=2, allow_nan=False), encoding='utf-8')
        print(f'original.png: {(folder/"original.png").resolve()}')
        print(f'protection.json: {path.resolve()}')
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
