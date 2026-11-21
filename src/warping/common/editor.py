"""Shared CLI, image-bound recipes, previews and preset galleries."""
from dataclasses import fields
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.warping.common.artifacts import run_path, provenance

from .deformation import warp_regions
from .landmarks import select_regions
from .model import validate_region
from .preview import tune, overlay, region_box


def fingerprint(image):
    digest = hashlib.sha256(str(image.size).encode('ascii'))
    digest.update(image.tobytes())
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save_run(folder, image_path, image, regions, edits, result, mask, metrics, spec, custom, diagnostics=False):
    folder.mkdir(parents=True, exist_ok=False)
    result.save(folder/'result.png')
    image.save(folder/'original.png')
    if diagnostics:
        mask.save(folder/'edit_mask.png')
        overlay(image, regions, spec, metrics).save(folder/'geometry.png')
    recipe = {'schema_version': 1, 'solver_version': metrics['solver_version'],
              'geometry_model': 'brow_centerline_v2' if spec.key == 'eyebrows' else spec.key,
              'feature': spec.key, 'image': str(image_path.resolve()),
              'image_size': list(image.size), 'image_sha256': fingerprint(image), 'regions': regions,
              'edits': {name: p.to_dict() for name, p in edits.items()}, 'target_points': custom}
    (folder/'edit.json').write_text(json.dumps(recipe, indent=2, allow_nan=False), encoding='utf-8')
    (folder/'run.json').write_text(json.dumps(dict(metrics, source=provenance()), indent=2, allow_nan=False), encoding='utf-8')
    difference = np.abs(np.asarray(image).astype(np.int16)-np.asarray(result).astype(np.int16))
    diff = Image.fromarray(np.clip(difference*4, 0, 255).astype(np.uint8))
    if diagnostics:
        diff.save(folder/'difference_x4.png')
    for name, box in [('comparison', (0, 0, *image.size)), ('detail_comparison', region_box(regions, image.size))]:
        if not diagnostics and name != 'comparison':
            continue
        pictures = [p.crop(box) for p in (image, result, diff)]
        if name == 'detail_comparison':
            pictures = [p.resize((p.width*2, p.height*2), Image.Resampling.NEAREST) for p in pictures]
        w, h = pictures[0].size
        panel = Image.new('RGB', (w*3, h+28), 'white'); draw = ImageDraw.Draw(panel)
        for index, (label, picture) in enumerate(zip(['Original', f'Ergebnis (min. {metrics["motion_scale"]*100:.1f}%)', 'Differenz x4'], pictures)):
            draw.text((index*w+6, 7), label, fill='black'); panel.paste(picture, (index*w, 28))
        panel.save(folder/f'{name}.png')
    # Ears also receive one close-up per side, so a full-face crop does not hide changes.
    if diagnostics and spec.paired:
        for name, region in regions.items():
            box = region_box({name: region}, image.size)
            original, edited = image.crop(box), result.crop(box)
            panel = Image.new('RGB', (original.width*4, original.height*2+28), 'white')
            draw = ImageDraw.Draw(panel)
            for i, (label, picture) in enumerate([('Original', original), ('Ergebnis', edited)]):
                draw.text((i*original.width*2+6, 7), label, fill='black')
                panel.paste(picture.resize((picture.width*2, picture.height*2), Image.Resampling.NEAREST), (i*original.width*2, 28))
            panel.save(folder/f'{name}_comparison.png')


def run(spec):
    parser = argparse.ArgumentParser(description=f'{spec.title}: lokales Warping mit Live-Reglern.')
    parser.add_argument('--image', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--select', nargs='?', const='all', help='Einmal manuell markieren; gepaarte Merkmale: image-left/image-right/both')
    source.add_argument('--edit', type=Path, help='Gespeichertes Rezept mit demselben Original laden')
    parser.add_argument('--regions', help='Auswahl aus gespeicherter Annotation; gepaarte Merkmale: image-left/image-right/both')
    parser.add_argument('--preset', choices=list(spec.presets))
    parser.add_argument('--compare-presets', nargs='+', choices=list(spec.presets))
    parser.add_argument('--per-region', type=Path, help='JSON: Regionsname -> Parameterüberschreibungen')
    parser.add_argument('--targets', type=Path, help='JSON: Regionsname -> explizite Zielpunkte')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--strict', action='store_true', help='Begrenzte Änderungen ablehnen')
    parser.add_argument('--output', type=Path, help='Eigener Ausgabeordner; Standard: lokal nach Branch getrennt')
    parser.add_argument('--diagnostics', action='store_true', help='Zusatzbilder mit Maske, Geometrie und Detailansichten speichern')
    parser.add_argument('--protect', type=int, default=0, metavar='ANZAHL', help='Zusätzliche Schutzpolygone manuell markieren')
    parser.add_argument('--protection', type=Path, help='Bildgebundene protection.json aus background.editor')
    for item in fields(spec.parameter_type):
        control = next(c for c in spec.parameter_type.CONTROLS if c.name == item.name)
        unit = 'Pixel, maximal 40%% der Merkmalsgröße' if control.unit == 'px' else f'{control.low} bis {control.high}'
        parser.add_argument('--'+item.name.replace('_', '-'), type=float,
                            help=f'{control.label}; neutral {item.default}; {unit}')
    args = parser.parse_args()
    try:
        with Image.open(args.image) as opened:
            image = ImageOps.exif_transpose(opened).convert('RGB')
        stored, custom = {}, {}
        if args.select:
            regions = select_regions(image, spec.names(args.select), spec)
        else:
            recipe = read_json(args.edit)
            if recipe.get('schema_version') != 1 or recipe.get('feature') != spec.key:
                raise ValueError('Rezeptversion oder Gesichtsmerkmal passt nicht.')
            if recipe['image_sha256'] != fingerprint(image) or recipe['image_size'] != list(image.size):
                raise ValueError('Rezept gehört zu einem anderen Originalbild.')
            regions, stored, custom = recipe['regions'], recipe['edits'], recipe.get('target_points', {})
        for name, region in regions.items():
            if name not in spec.names('all'):
                raise ValueError('Unbekannter Regionsname im Rezept.')
            validate_region(region, spec, image.size)
        if args.protect < 0:
            raise ValueError('--protect muss mindestens 0 sein.')
        polygons = []
        if args.protection:
            from ..background.protection import load_protection
            polygons.extend(load_protection(args.protection, image))
        if args.protect:
            from ..background.protection import select_polygons
            polygons.extend(select_polygons(image, args.protect))
        if polygons:
            first = next(iter(regions))
            regions[first]['protected_polygons'] = list(regions[first].get('protected_polygons', []))+polygons
        names = spec.names(args.regions) if args.regions else list(stored or regions)
        if not set(names) <= set(regions):
            raise ValueError('Ausgewählte Region ist nicht annotiert.')
        overrides = {item.name: getattr(args, item.name) for item in fields(spec.parameter_type) if getattr(args, item.name) is not None}
        individual = read_json(args.per_region) if args.per_region else {}
        if not set(individual) <= set(names):
            raise ValueError('Parameter für nicht ausgewählte Region.')
        edits = {}
        for name in names:
            values = dict(spec.presets[args.preset]) if args.preset else dict(stored.get(name, {}))
            values.update(overrides); values.update(individual.get(name, {}))
            edits[name] = spec.parameter_type(**values)
        custom = {n: p for n, p in custom.items() if n in names}
        if args.preset or overrides:
            custom = {}
        if args.targets:
            custom = read_json(args.targets)
        if args.preview and (custom or args.compare_presets):
            raise ValueError('Zielpunkte/Galerie ohne Live-Parametervorschau starten.')
        if args.preview:
            regions, edits = tune(image, regions, edits, spec, auto_limit=not args.strict)
        if args.compare_presets:
            if custom:
                raise ValueError('Zielpunkte nicht mit Galerie kombinieren.')
            if len(set(args.compare_presets)) != len(args.compare_presets):
                raise ValueError('Doppelte Presets im Vergleich.')
            variants = [(label, {n: spec.parameter_type(**spec.presets[label]) for n in names}) for label in args.compare_presets]
        else:
            variants = [('result', edits)]
        computed = [(label, params, *warp_regions(image, regions, params, spec, auto_limit=not args.strict, target_points=custom))
                    for label, params in variants]
        root = run_path(args.output, spec.key, args.image)
        for label, params, result, mask, metrics in computed:
            folder = root/label if args.compare_presets else root
            save_run(folder, args.image, image, regions, params, result, mask, metrics, spec, custom, diagnostics=args.diagnostics)
            print(f'{folder}: kleinste angewandte Stärke {metrics["motion_scale"]*100:.1f}%')
            for name, actual in metrics['effective_geometry'].items():
                print(f'  {name}: Stärke {actual["motion_scale"]*100:.1f}%, '
                      f'Breite {actual["requested_width_ratio"]:.2f} -> {actual["width_ratio"]:.2f}, '
                      f'Höhe {actual["requested_height_ratio"]:.2f} -> {actual["height_ratio"]:.2f}')
            for filename in ('original.png', 'result.png', 'edit.json', 'run.json'):
                print(f'{filename}: {(folder/filename).resolve()}')
        if args.compare_presets:
            # One gallery per region keeps ears individually large enough to inspect.
            for name, region in regions.items():
                box = region_box({name: region}, image.size)
                pictures = [('Original', image.crop(box)), *[(f'{label} ({m["motion_scale"]*100:.1f}%)', r.crop(box)) for label, _, r, _, m in computed]]
                w, h = pictures[0][1].size; row_height = h*2+28
                panel = Image.new('RGB', (w*2, row_height*len(pictures)), 'white'); draw = ImageDraw.Draw(panel)
                for row, (label, picture) in enumerate(pictures):
                    draw.text((6, row*row_height+7), label, fill='black')
                    panel.paste(picture.resize((w*2, h*2), Image.Resampling.NEAREST), (0, row*row_height+28))
                panel.save(root/f'{name}_gallery.png')
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
