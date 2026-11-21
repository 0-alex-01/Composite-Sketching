"""Prepare, validate and save DragDiffusion experiments without GPU dependencies."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]


def git_value(*args, cwd=ROOT):
    try:
        return subprocess.check_output(['git', '-C', str(cwd), *args], text=True,
                                       stderr=subprocess.DEVNULL, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def source_info():
    return {'branch': git_value('symbolic-ref', '--short', 'HEAD'),
            'commit': git_value('rev-parse', 'HEAD'),
            'dirty': bool(git_value('status', '--porcelain'))}


def branch_folder():
    identity = git_value('symbolic-ref', '--short', 'HEAD') or git_value('rev-parse', '--short', 'HEAD') or 'no-git'
    slug = re.sub(r'[^a-zA-Z0-9._-]+', '-', identity).strip('.-') or 'branch'
    return slug + '-' + hashlib.sha256(identity.encode()).hexdigest()[:8]


def fingerprint(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def load_image(path):
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert('RGB')


def validate(recipe, image, mask):
    if recipe.get('schema_version') != 1 or recipe.get('method') != 'dragdiffusion':
        raise ValueError('Unbekanntes DragDiffusion-Rezept.')
    if recipe['image_size'] != list(image.size) or recipe['image_sha256'] != fingerprint(image):
        raise ValueError('Originalbild passt nicht zum Rezept.')
    if image.width % 8 or image.height % 8:
        raise ValueError('Arbeitsbild muss durch 8 teilbare Abmessungen haben.')
    values = np.asarray(mask)
    if mask.size != image.size or values.ndim != 2 or not set(np.unique(values)) <= {0, 255} or not values.any():
        raise ValueError('Maske muss nichtleer, binär (0/255) und so groß wie das Bild sein.')
    if recipe['mask_sha256'] != fingerprint(mask):
        raise ValueError('Maske passt nicht zum Rezept.')
    points = recipe['points']
    if not isinstance(points, list) or not points or len(points) % 2:
        raise ValueError('Punkte abwechselnd als Start und Ziel angeben; mindestens ein Paar.')
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError('Punkte benötigen [x, y].')
        x, y = point
        if not np.isfinite([x, y]).all() or not (4 <= x < image.width-4 and 4 <= y < image.height-4):
            raise ValueError('Punkt muss endlich sein und mindestens 4 Pixel Abstand zum Bildrand haben.')
        if not values[int(y), int(x)]:
            raise ValueError('Start- und Zielpunkte müssen in der Bearbeitungsmaske liegen.')
    if not isinstance(recipe['prompt'], str) or not recipe['prompt'].strip():
        raise ValueError('Eine Beschreibung des Originalbildes ist erforderlich.')
    config = recipe['config']
    if set(config) != set(DEFAULT_CONFIG):
        raise ValueError('Konfiguration enthält unbekannte oder fehlende Parameter.')
    for key in ['model', 'vae']:
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f'{key} fehlt.')
    for key in ['lora_steps', 'lora_batch_size', 'lora_rank', 'n_pix_step']:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} muss eine positive ganze Zahl sein.')
    for key in ['lora_lr', 'latent_lr', 'lam', 'inversion_strength']:
        if not isinstance(config[key], (int, float)) or not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'{key} muss endlich und positiv sein.')
    if not 1 <= round(config['inversion_strength'] * 50) < 50:
        raise ValueError('Inversion muss zwischen 1 und 49 von 50 Schritten liegen.')
    if config['seed'] != 42:
        raise ValueError('Der offizielle Realbild-Backend verwendet fest Seed 42.')


DEFAULT_CONFIG = {
    'model': 'runwayml/stable-diffusion-v1-5', 'vae': 'default', 'seed': 42,
    'lora_steps': 80, 'lora_lr': 0.0005, 'lora_batch_size': 4, 'lora_rank': 16,
    'n_pix_step': 80, 'inversion_strength': 0.7, 'lam': 0.1, 'latent_lr': 0.01,
}


def select(image, pairs):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(image)
    ax.set_title('Bearbeitungsbereich als Polygon: mindestens 3 Klicks; Enter beendet')
    polygon = plt.ginput(-1, timeout=0)
    if len(polygon) < 3:
        plt.close(fig)
        raise ValueError('Maskenauswahl abgebrochen.')
    ax.plot(*zip(*(polygon + polygon[:1])), color='yellow')
    points = []
    for index in range(pairs * 2):
        ax.set_title(f'Paar {index//2+1}/{pairs}: ' + ('Startpunkt' if index % 2 == 0 else 'Zielpunkt'))
        fig.canvas.draw_idle()
        clicked = plt.ginput(1, timeout=0)
        if not clicked:
            plt.close(fig)
            raise ValueError('Punktauswahl abgebrochen.')
        point = list(clicked[0]); points.append(point)
        ax.plot(*point, 'ro' if index % 2 == 0 else 'bo')
    plt.close(fig)
    mask = Image.new('L', image.size)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)
    return points, mask


def prepare(image_path, prompt, *, selection=None, mask_path=None, pairs=1, max_side=512,
            output=None, config=None):
    original = load_image(image_path)
    if max_side < 64 or pairs < 1:
        raise ValueError('max-side mindestens 64; pairs mindestens 1.')
    scale = min(1, max_side / max(original.size))
    size = tuple(max(8, int(d * scale) // 8 * 8) for d in original.size)
    image = original.resize(size, Image.Resampling.LANCZOS)
    if selection is None:
        points, mask = select(image, pairs)
    else:
        if not isinstance(selection, list) or not selection or len(selection) % 2:
            raise ValueError('Importierte Punkte müssen eine Liste vollständiger Start-Ziel-Paare sein.')
        if any(not isinstance(p, (list, tuple)) or len(p) != 2 for p in selection):
            raise ValueError('Importierte Punkte benötigen jeweils [x, y].')
        # Imported coordinates always refer to the oriented full-resolution original.
        points = [[p[0] * size[0]/original.width, p[1] * size[1]/original.height] for p in selection]
        with Image.open(mask_path) as opened:
            if opened.size != original.size:
                raise ValueError('Importmaske muss zur EXIF-ausgerichteten Originalgröße passen.')
            raw = np.asarray(opened.convert('L'))
            if not set(np.unique(raw)) <= {0, 1, 255}:
                raise ValueError('Importmaske muss binär sein (0/1 oder 0/255).')
            mask = Image.fromarray((raw > 0).astype(np.uint8)*255).resize(size, Image.Resampling.NEAREST)
    recipe = {'schema_version': 1, 'method': 'dragdiffusion', 'image': 'input.png', 'mask': 'mask.png',
              'image_size': list(size), 'image_sha256': fingerprint(image), 'mask_sha256': fingerprint(mask),
              'original': {'path': str(Path(image_path).resolve()), 'size': list(original.size),
                           'sha256': fingerprint(original)},
              'points': points, 'prompt': prompt, 'config': dict(DEFAULT_CONFIG, **(config or {})),
              'prepared_on': source_info()}
    validate(recipe, image, mask)
    folder = Path(output) if output else ROOT/'data/dragdiffusion/inputs'/branch_folder()/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    if folder.exists():
        raise ValueError('Vorbereitungsordner existiert bereits; einen neuen Pfad wählen.')
    # Commit a complete package at once; invalid/cancelled selections leave no empty runs.
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temporary:
        staged = Path(temporary)/'package'; staged.mkdir()
        image.save(staged/'input.png'); mask.save(staged/'mask.png')
        write_json(staged/'edit.json', recipe)
        staged.rename(folder)
    return folder/'edit.json'


def load_recipe(path):
    path = Path(path).resolve()
    recipe = read_json(path)
    # Portable packages only reference their own files.
    for key in ['image', 'mask']:
        if recipe[key] not in ['input.png', 'mask.png']:
            raise ValueError('Rezept muss input.png und mask.png im eigenen Ordner verwenden.')
    if recipe['image'] != 'input.png' or recipe['mask'] != 'mask.png':
        raise ValueError('Bild- und Maskendatei vertauscht.')
    image = load_image(path.parent/recipe['image'])
    with Image.open(path.parent/recipe['mask']) as opened:
        mask = opened.convert('L')
    validate(recipe, image, mask)
    return recipe, image, mask


def comparison(image, result):
    difference = np.abs(np.asarray(image).astype(np.int16) - np.asarray(result).astype(np.int16))
    diff = Image.fromarray(np.clip(difference*4, 0, 255).astype(np.uint8))
    panel = Image.new('RGB', (image.width*3, image.height+28), 'white')
    draw = ImageDraw.Draw(panel)
    for index, (label, picture) in enumerate(zip(['Original', 'Ergebnis', 'Differenz x4'], [image, result, diff])):
        draw.text((index*image.width+6, 7), label, fill='black')
        panel.paste(picture, (index*image.width, 28))
    return panel


def save_result(folder, recipe, image, mask, result, metadata):
    if not isinstance(result, Image.Image) or result.mode != 'RGB' or result.size != image.size:
        raise ValueError('Backend-Ergebnis muss ein RGB-Bild in Arbeitsauflösung sein.')
    difference = np.abs(np.asarray(image).astype(np.int16)-np.asarray(result).astype(np.int16))
    outside = np.asarray(mask) == 0
    metadata = dict(metadata, image_size=list(image.size),
                    mean_absolute_difference=float(difference.mean()),
                    outside_mask_mean_absolute_difference=float(difference[outside].mean()) if outside.any() else None,
                    changed_pixels=int(np.any(difference, axis=2).sum()))
    folder = Path(folder)
    if folder.exists():
        raise ValueError('Ergebnisordner existiert bereits; nichts überschrieben.')
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temporary:
        staged = Path(temporary)/'result'; staged.mkdir()
        result.save(staged/'result.png')
        comparison(image, result).save(staged/'comparison.png')
        write_json(staged/'edit.json', recipe)
        write_json(staged/'run.json', metadata)
        staged.rename(folder)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--prompt', required=True, help='Beschreibung des Originalbildes, keine Änderungsanweisung')
    parser.add_argument('--points', type=Path, help='JSON-Liste [Start, Ziel, ...] in Originalpixeln; sonst interaktiv')
    parser.add_argument('--mask', type=Path)
    parser.add_argument('--pairs', type=int, default=1)
    parser.add_argument('--max-side', type=int, default=512)
    parser.add_argument('--config', type=Path, help='JSON mit Parameterüberschreibungen')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if bool(args.points) != bool(args.mask):
        parser.error('--points und --mask gemeinsam angeben.')
    try:
        print(prepare(args.image, args.prompt, selection=read_json(args.points) if args.points else None,
                      mask_path=args.mask, pairs=args.pairs, max_side=args.max_side, output=args.output,
                      config=read_json(args.config) if args.config else None))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
