"""Contour-based eye editing, presets, parameter recipes and reproducible sweeps."""
from dataclasses import fields, replace
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.warping.common.artifacts import run_path, provenance

from .deformation import warp_eyes
from .landmarks import select_eyes, from_mask, validate_eye
from .parameters import EyeParameters, PRESETS
from .preview import tune, overlay, eye_box


def fingerprint(image):
    digest = hashlib.sha256()
    digest.update(str(image.size).encode('ascii')); digest.update(image.tobytes())
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save_run(folder, image, image_path, eyes, edits, result, mask, metrics, custom, diagnostics=False):
    folder.mkdir(parents=True, exist_ok=False)
    result.save(folder/'result.png')
    image.save(folder/'original.png')
    if diagnostics:
        mask.save(folder/'edit_mask.png')
        overlay(image, eyes, metrics).save(folder/'geometry.png')
    recipe = {'schema_version': 1, 'solver_version': metrics['solver_version'],
              'image': str(image_path.resolve()), 'image_size': list(image.size),
              'image_sha256': fingerprint(image), 'eyes': eyes,
              'edits': {name: p.to_dict() for name, p in edits.items()}, 'target_contours': custom}
    (folder/'edit.json').write_text(json.dumps(recipe, indent=2, allow_nan=False), encoding='utf-8')
    (folder/'run.json').write_text(json.dumps(dict(metrics, source=provenance()), indent=2, allow_nan=False), encoding='utf-8')
    difference = np.abs(np.asarray(image).astype(np.int16)-np.asarray(result).astype(np.int16))
    diff = Image.fromarray(np.clip(difference*4, 0, 255).astype(np.uint8))

    if diagnostics:
        diff.save(folder/'difference_x4.png')
    for name, region in [('comparison', (0, 0, *image.size)), ('eye_comparison', eye_box(eyes, image.size))]:
        if not diagnostics and name != 'comparison':
            continue
        pictures = [image.crop(region), result.crop(region), diff.crop(region)]
        if name == 'eye_comparison':
            pictures = [p.resize((p.width*2, p.height*2), Image.Resampling.NEAREST) for p in pictures]
        w, h = pictures[0].size
        panel = Image.new('RGB', (w*3, h+28), 'white'); draw = ImageDraw.Draw(panel)
        for i, (title, picture) in enumerate(zip(['Original', f'Ergebnis (min. {metrics["motion_scale"]*100:.1f}%)', 'Differenz x4'], pictures)):
            draw.text((i*w+6, 7), title, fill='black'); panel.paste(picture, (i*w, 28))
        panel.save(folder/f'{name}.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--select', choices=['image-left', 'image-right', 'both'])
    source.add_argument('--edit', type=Path, help='Gespeicherte edit.json erneut vom Original auswerten')
    source.add_argument('--from-legacy', type=Path, help='Bisherige points.json; benötigt --mask und --class-id')
    parser.add_argument('--mask', type=Path, help='MaskGAN-Klassenkarte, IDs 4/5 für Augen')
    parser.add_argument('--class-id', type=int, choices=[4, 5])
    parser.add_argument('--eye-name', choices=['image-left', 'image-right'], help='Benennung beim Import')
    parser.add_argument('--eyes', choices=['image-left', 'image-right', 'both'], help='Bearbeitete Augen in vorhandener Annotation')
    parser.add_argument('--preset', choices=list(PRESETS))
    parser.add_argument('--per-eye', type=Path, help='JSON: Augenname -> Parameterüberschreibungen')
    parser.add_argument('--targets', type=Path, help='JSON: Augenname -> acht explizite Zielkonturpunkte')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--strict', action='store_true', help='Unerreichbare Änderung ablehnen statt abschwächen')
    parser.add_argument('--sweep-tilt', nargs='+', type=float, help='Mehrere Neigungen aus demselben Original vergleichen')
    parser.add_argument('--compare-presets', nargs='+', choices=list(PRESETS),
                        help='Galerie aus neutralen Parametern; Iris-Modus wird übernommen')
    parser.add_argument('--output', type=Path, help='Eigener Ausgabeordner; Standard: lokal nach Branch getrennt')
    parser.add_argument('--diagnostics', action='store_true', help='Zusatzbilder mit Maske, Geometrie und Detailansichten speichern')
    for item in fields(EyeParameters):
        flag = '--'+item.name.replace('_', '-')
        if item.name == 'iris_mode':
            parser.add_argument(flag, choices=['fixed', 'follow', 'free'])
        else:
            parser.add_argument(flag, type=float)
    args = parser.parse_args()
    try:
        with Image.open(args.image) as opened:
            image = ImageOps.exif_transpose(opened).convert('RGB')
        stored, custom = {}, {}
        if args.select:
            names = ['image-left', 'image-right'] if args.select == 'both' else [args.select]
            eyes = select_eyes(image, names)
        elif args.edit:
            recipe = read_json(args.edit)
            if recipe.get('schema_version') != 1:
                raise ValueError('Unbekannte Rezeptversion.')
            if recipe['image_sha256'] != fingerprint(image) or recipe['image_size'] != list(image.size):
                raise ValueError('Rezept gehört zu einem anderen Originalbild.')
            eyes, stored, custom = recipe['eyes'], recipe['edits'], recipe.get('target_contours', {})
        else:
            if not args.mask or args.class_id is None or not args.eye_name:
                raise ValueError('--from-legacy benötigt --mask, --class-id und --eye-name.')
            legacy = read_json(args.from_legacy)
            if 'image_size' in legacy and legacy['image_size'] != list(image.size):
                raise ValueError('Legacy-Punkte haben andere Bildabmessungen.')
            if 'image_rgb_sha256' in legacy and legacy['image_rgb_sha256'] != hashlib.sha256(image.tobytes()).hexdigest():
                raise ValueError('Legacy-Punkte gehören zu einem anderen Bild.')
            with Image.open(args.mask) as opened:
                labels = np.asarray(opened)
            if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0 or labels.max() > 18:
                raise ValueError('Maske muss eine zweidimensionale MaskGAN-Klassenkarte (0–18) sein.')
            eyes = {args.eye_name: from_mask(image, labels, legacy, args.class_id)}
        for eye in eyes.values():
            validate_eye(eye, image.size)
        names = list(stored) if stored else list(eyes)
        if args.eyes:
            names = list(eyes) if args.eyes == 'both' else [args.eyes]
        if not set(names) <= set(eyes):
            raise ValueError('Ausgewähltes Auge ist nicht annotiert.')
        overrides = {item.name: getattr(args, item.name) for item in fields(EyeParameters)
                     if getattr(args, item.name) is not None}
        individual = read_json(args.per_eye) if args.per_eye else {}
        if not set(individual) <= set(names):
            raise ValueError('--per-eye enthält ein nicht ausgewähltes Auge.')
        edits = {}
        for name in names:
            values = dict(stored.get(name, {}))
            if args.preset:
                values = dict(PRESETS[args.preset])
            values.update(overrides); values.update(individual.get(name, {}))
            edits[name] = EyeParameters(**values)
        custom = {name: points for name, points in custom.items() if name in names}
        if args.preset or any(key not in ('iris_mode', 'iris_scale', 'gaze_x', 'gaze_y') for key in overrides):
            # A new shape instruction resumes parametric control of the lids.
            custom = {}
        if args.targets:
            custom = read_json(args.targets)
        if args.preview and custom:
            raise ValueError('Explizite Zielkonturen per JSON werden ohne Parameter-Vorschau ausgewertet.')
        if args.preview:
            edits = tune(image, eyes, edits, auto_limit=not args.strict,
                         initial_iris_mode=args.iris_mode)
        if args.sweep_tilt and custom:
            raise ValueError('Neigungsvergleich nicht mit expliziten Zielkonturen kombinieren.')
        if args.compare_presets and (args.sweep_tilt or custom or args.preview):
            raise ValueError('Preset-Galerie ohne Neigungsvergleich, Zielkonturen oder Live-Vorschau starten.')
        batch = bool(args.sweep_tilt or args.compare_presets)
        if args.compare_presets:
            variants = [(name, {n: EyeParameters(**dict(PRESETS[name], iris_mode=p.iris_mode)) for n, p in edits.items()})
                        for name in args.compare_presets]
        elif args.sweep_tilt:
            variants = [(f'tilt_{angle:+g}_deg', {n: replace(p, tilt_deg=angle) for n, p in edits.items()}) for angle in args.sweep_tilt]
        else:
            variants = [('result', edits)]
        if len({label for label, _ in variants}) != len(variants):
            raise ValueError('Vergleich enthält doppelte Varianten.')
        # Compute all variants before writing, so an invalid recipe leaves no partial run.
        computed = [(label, params, *warp_eyes(image, eyes, params, target_contours=custom, auto_limit=not args.strict))
                    for label, params in variants]
        root = run_path(args.output, 'eyes', args.image)
        for label, params, result, mask, metrics in computed:
            folder = root/label if batch else root
            save_run(folder, image, args.image, eyes, params, result, mask, metrics, custom, diagnostics=args.diagnostics)
            print(f'{folder}: kleinste angewandte Stärke {metrics["motion_scale"]*100:.1f}%')
            for filename in ('original.png', 'result.png', 'edit.json', 'run.json'):
                print(f'{filename}: {(folder/filename).resolve()}')
            for name, geometry in metrics['effective_geometry'].items():
                print(f'  {name}: Stärke {geometry["motion_scale"]*100:.1f}%, '
                      f'Öffnung {geometry["requested_opening_ratio"]:.2f} -> {geometry["measured_opening_ratio"]:.2f}, '
                      f'Neigungsänderung {geometry["measured_tilt_change_deg"]:.2f} Grad')
        if batch:
            box = eye_box(eyes, image.size); original = image.crop(box)
            w, h = original.size
            row_height = h*2+28
            panel = Image.new('RGB', (w*2, row_height*(len(computed)+1)), 'white')
            draw = ImageDraw.Draw(panel)
            for row, (label, picture) in enumerate([('Original', original), *[(f'{label} ({metrics["motion_scale"]*100:.1f}%)', result.crop(box)) for label, _, result, _, metrics in computed]]):
                draw.text((5, row*row_height+5), label, fill='black')
                panel.paste(picture.resize((w*2, h*2), Image.Resampling.NEAREST), (0, row*row_height+28))
            panel.save(root/('tilt_sweep.png' if args.sweep_tilt else 'preset_gallery.png'))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
