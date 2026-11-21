"""Prepare square aligned portraits, masks and points for staged DragGAN experiments."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

# CPU-only artifact utilities; this import never loads a diffusion model.
from src.dragdiffusion.experiment import (ROOT, branch_folder, fingerprint, load_image,
                                         read_json, write_json, select, source_info)

DEFAULT_CONFIG = {
    'seed': 42, 'inversion_steps': 200, 'inversion_lr': 0.05,
    'pixel_weight': 1.0, 'lpips_weight': 1.0, 'checkpoint_every': 10,
    'drag_steps': 100, 'drag_lr': 0.001, 'lambda_mask': 20.0, 'ops': 'ref',
}


def validate(recipe, image, mask):
    if recipe.get('schema_version') != 1 or recipe.get('method') != 'draggan':
        raise ValueError('Unbekanntes DragGAN-Rezept.')
    if list(image.size) != recipe['image_size'] or fingerprint(image) != recipe['image_sha256']:
        raise ValueError('Arbeitsbild passt nicht zum Rezept.')
    if image.width != image.height or image.width < 64 or image.width & (image.width-1):
        raise ValueError('Arbeitsbild muss quadratisch sein; Seitenlänge als Zweierpotenz ab 64.')
    values = np.asarray(mask)
    if mask.size != image.size or values.ndim != 2 or not set(np.unique(values)) <= {0, 255} or not values.any():
        raise ValueError('Binäre, nichtleere Maske (0/255) in Arbeitsauflösung erforderlich.')
    if fingerprint(mask) != recipe['mask_sha256']:
        raise ValueError('Maske passt nicht zum Rezept.')
    points = recipe['points']
    if not isinstance(points, list) or not points or len(points) % 2:
        raise ValueError('Mindestens ein vollständiges Start-Ziel-Paar erforderlich.')
    for point in points:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ValueError('Punktformat: [x, y].')
        x, y = point
        if not np.isfinite([x, y]).all() or not (4 <= x < image.width-4 and 4 <= y < image.height-4):
            raise ValueError('Punkte benötigen mindestens 4 Pixel Abstand zum Bildrand.')
        if not values[int(y), int(x)]:
            raise ValueError('Start und Ziel müssen innerhalb der weißen Bearbeitungsmaske liegen.')
    config = recipe['config']
    if set(config) != set(DEFAULT_CONFIG):
        raise ValueError('Unbekannte oder fehlende Konfigurationsparameter.')
    for key in ['inversion_steps', 'drag_steps', 'checkpoint_every']:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key}: positive ganze Zahl erforderlich.')
    if type(config['seed']) is not int or not 0 <= config['seed'] < 2**32:
        raise ValueError('seed muss eine ganze Zahl zwischen 0 und 2**32-1 sein.')
    for key in ['inversion_lr', 'drag_lr', 'pixel_weight', 'lpips_weight', 'lambda_mask']:
        if not isinstance(config[key], (int, float)) or not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'{key}: endlicher positiver Wert erforderlich.')
    if config['ops'] not in ['ref', 'cuda']:
        raise ValueError('ops muss ref oder cuda sein.')


def prepare(image_path, *, output=None, selection=None, mask_path=None, pairs=1, resolution=512, config=None):
    original = load_image(image_path)
    if original.width != original.height:
        raise ValueError('Für FFHQ zuerst einen quadratischen Gesichtsausschnitt erstellen; kein stilles Zuschneiden.')
    if pairs < 1:
        raise ValueError('Mindestens ein Punktpaar auswählen.')
    image = original.resize((resolution, resolution), Image.Resampling.LANCZOS)
    if selection is None:
        points, mask = select(image, pairs)
    else:
        if not isinstance(selection, list) or not selection or len(selection) % 2 or any(len(p) != 2 for p in selection):
            raise ValueError('Punkte: Liste vollständiger Start-Ziel-Paare in Originalpixeln.')
        points = [[p[0]*resolution/original.width, p[1]*resolution/original.height] for p in selection]
        with Image.open(mask_path) as opened:
            raw = np.asarray(opened.convert('L'))
            if opened.size != original.size or not set(np.unique(raw)) <= {0, 1, 255}:
                raise ValueError('Importmaske muss binär sein und zur ausgerichteten Originalgröße passen.')
            mask = Image.fromarray((raw > 0).astype(np.uint8)*255).resize(image.size, Image.Resampling.NEAREST)
    recipe = {'schema_version': 1, 'method': 'draggan', 'image': 'input.png', 'mask': 'mask.png',
              'image_size': list(image.size), 'image_sha256': fingerprint(image), 'mask_sha256': fingerprint(mask),
              'points': points, 'config': dict(DEFAULT_CONFIG, **(config or {})), 'prepared_on': source_info(),
              'original': {'path': str(Path(image_path).resolve()), 'size': list(original.size), 'sha256': fingerprint(original)}}
    validate(recipe, image, mask)
    folder = Path(output) if output else ROOT/'data/draggan/inputs'/branch_folder()/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    if folder.exists():
        raise ValueError('Paketordner existiert bereits; nichts überschrieben.')
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temporary:
        staged = Path(temporary)/'package'; staged.mkdir()
        image.save(staged/'input.png'); mask.save(staged/'mask.png'); write_json(staged/'edit.json', recipe)
        staged.rename(folder)
    return folder/'edit.json'


def load_recipe(path):
    path = Path(path).resolve(); recipe = read_json(path)
    if recipe['image'] != 'input.png' or recipe['mask'] != 'mask.png':
        raise ValueError('Paket muss input.png und mask.png im eigenen Ordner verwenden.')
    image = load_image(path.parent/'input.png')
    with Image.open(path.parent/'mask.png') as opened:
        mask = opened.convert('L')
    validate(recipe, image, mask)
    return recipe, image, mask


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--points', type=Path)
    parser.add_argument('--mask', type=Path)
    parser.add_argument('--pairs', type=int, default=1)
    parser.add_argument('--resolution', type=int, default=512)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path)
    args = parser.parse_args(argv)
    if bool(args.points) != bool(args.mask):
        parser.error('--points und --mask zusammen verwenden.')
    try:
        print(prepare(args.image, output=args.output, selection=read_json(args.points) if args.points else None,
                      mask_path=args.mask, pairs=args.pairs, resolution=args.resolution,
                      config=read_json(args.config) if args.config else None))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
