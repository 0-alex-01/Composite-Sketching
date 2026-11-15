"""Manuelle MaskGAN-Tests mit eigenen Bildern, automatischer Facer-Maske und Seedvergleich."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from src.compare_images import compare_images
from .inference import MaskGAN, output_image, prepare_image, sha256
from .labels import load_mask
from .labels import convert_facer
from .edit_nose import edit_nose
from .edit_lip import edit_lip, LIP_CLASSES
from .edit_eye import edit_eye, EYE_CLASSES
from .local_edit import local_feature_mask, composite_local, FEATURE_CLASSES

DEFAULT_CHECKPOINT = Path('data/maskgan/checkpoints/label2face_512p/latest_net_G.pth')
SAMPLES = Path('external/CelebAMask-HQ/MaskGAN_demo/samples')


def evaluate(before, after, labels):
    regions = {'all': np.ones(labels.shape, dtype=bool), 'skin': labels == 1,
               'eyes': np.isin(labels, [4, 5]), 'mouth': np.isin(labels, [10, 11, 12]),
               'nose': labels == 2, 'upper_lip': labels == 11,
               'lower_lip': labels == 12, 'mouth_interior': labels == 10,
               'left_eye': labels == 4, 'right_eye': labels == 5}
    return {name: compare_images(before, after, threshold=3,
                                mask=Image.fromarray(selected.astype(np.uint8) * 255))
            if selected.any() else None for name, selected in regions.items()}


def segment_image(image, device):
    # Import lazily: prepared MaskGAN masks do not require Facer or model downloads.
    from src.segmentation.segmentation_utils import FaceSegmenter
    segmenter = FaceSegmenter(device=device)
    labels = segmenter.segment(image).numpy()
    if not np.any(labels):
        raise ValueError('Facer hat kein Gesicht erkannt. Anderes Bild oder passende Klassenmaske verwenden.')
    return convert_facer(labels, segmenter.parser.label_names)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_case(model, image_path, mask_path, output, target_path=None, *, seed=42,
             original_labels=None, nose_width=1.0, local=False, margin=6, feather=3,
             feature='nose', lip_width=1.0, lip_height=1.0,
             eye_width=1.0, eye_height=1.0, eye_shift_y=0):
    before, tensor = prepare_image(image_path)
    original = original_labels if original_labels is not None else load_mask(mask_path)
    local = local or feature != 'nose'
    if target_path:
        target = load_mask(target_path)
    elif feature in EYE_CLASSES:
        target = edit_eye(original, feature, width=eye_width, height=eye_height, shift_y=eye_shift_y)
    elif feature in LIP_CLASSES:
        target = edit_lip(original, feature, width=lip_width, height=lip_height)
    else:
        target = edit_nose(original, nose_width) if nose_width != 1 else original.copy()
    if original.shape != (512, 512) or target.shape != original.shape:
        raise ValueError('Beide Klassenmasken müssen 512 × 512 sein; gegebenenfalls zuvor mit Nearest skalieren.')
    start = time.perf_counter()
    seed_everything(seed)
    raw = output_image(model.inference(target, original, tensor))
    elapsed = time.perf_counter() - start
    alpha = local_feature_mask(original, target, feature=feature, margin=margin, feather=feather) if local else None
    after = composite_local(before, raw, alpha) if local else raw
    output.mkdir(parents=True, exist_ok=False)
    before.save(output / 'original_512.png')
    after.save(output / 'result.png')
    raw.save(output / 'result_raw.png')
    if local:
        alpha.save(output / 'edit_mask.png')
    Image.fromarray(original).save(output / 'original_mask.png')
    Image.fromarray(target).save(output / 'target_mask.png')
    if feature in EYE_CLASSES:
        # Dataset left/right names may be mistaken for screen coordinates. Show
        # both original classes and the selected target explicitly on the image.
        preview = before.copy()
        draw = ImageDraw.Draw(preview)
        for name, class_id in EYE_CLASSES.items():
            ys, xs = np.where(original == class_id)
            if len(xs):
                box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                draw.rectangle(box, outline='yellow', width=1)
                draw.text((box[0], max(0, box[1] - 14)), name, fill='yellow')
        ys, xs = np.where(target == FEATURE_CLASSES[feature])
        if len(xs):
            draw.rectangle((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), outline='cyan', width=1)
        preview.save(output / 'eye_selection.png')
    # Fixed gain permits comparisons across runs; no auto-contrast per result.
    difference = np.abs(np.asarray(before).astype(np.int16) - np.asarray(after).astype(np.int16))
    diff = Image.fromarray(np.clip(difference * 4, 0, 255).astype(np.uint8))
    diff.save(output / 'difference_x4.png')
    panel = Image.new('RGB', (1536, 540), 'white')
    draw = ImageDraw.Draw(panel)
    for i, (title, picture) in enumerate([('Original (512)', before), ('Lokal' if local else 'MaskGAN', after), ('Differenz x4', diff)]):
        draw.text((i * 512 + 10, 7), title, fill='black')
        panel.paste(picture, (i * 512, 28))
    panel.save(output / 'comparison.png')
    if local:
        panel = Image.new('RGB', (1536, 540), 'white')
        draw = ImageDraw.Draw(panel)
        for i, (title, picture) in enumerate([('Original (512)', before), ('MaskGAN roh', raw), (feature, after)]):
            draw.text((i * 512 + 10, 7), title, fill='black')
            panel.paste(picture, (i * 512, 28))
        panel.save(output / 'local_comparison.png')
    metadata = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'mode': 'reconstruction' if np.array_equal(original, target) else 'edit',
        'identical_masks': bool(np.array_equal(original, target)),
        'image': str(image_path.resolve()), 'image_sha256': sha256(image_path),
        'mask': str(mask_path.resolve()) if mask_path else 'Facer farl/celebm/448 on prepared RGB 512',
        'mask_sha256': sha256(output / 'original_mask.png'),
        'target': str(target_path.resolve()) if target_path else (
            f'nose_width={nose_width}' if feature == 'nose' else
            f'{feature}: width={eye_width}, height={eye_height}, shift_y={eye_shift_y}' if feature in EYE_CLASSES else
            f'{feature}: width={lip_width}, height={lip_height}'),
        'target_sha256': sha256(output / 'target_mask.png'),
        'checkpoint': str(model.checkpoint.resolve()), 'checkpoint_sha256': sha256(model.checkpoint),
        'network_sha256': sha256(Path(__file__).parent / 'original/networks.py'),
        'torch': torch.__version__, 'python': platform.python_version(),
        'device': str(model.device), 'seconds': elapsed, 'seed': seed,
        'nose_width': nose_width,
        'feature': feature,
        'feature_class_id': FEATURE_CLASSES[feature],
        'lip_width': lip_width if feature in LIP_CLASSES else None,
        'lip_height': lip_height if feature in LIP_CLASSES else None,
        'eye_width': eye_width if feature in EYE_CLASSES else None,
        'eye_height': eye_height if feature in EYE_CLASSES else None,
        'eye_shift_y_px': eye_shift_y if feature in EYE_CLASSES else None,
        'local_composite': local,
        'local_margin_px': margin if local else None,
        'local_feather_px': feather if local else None,
        'outside_edit_mask_identical': bool(np.array_equal(
            np.asarray(before)[np.asarray(alpha) == 0],
            np.asarray(after)[np.asarray(alpha) == 0])) if local else None,
        'seed_note': 'GlobalGenerator has no noise input; different seeds are expected to produce identical outputs.',
        'resolution': [512, 512], 'image_resize': 'PIL bicubic', 'dtype': 'float32',
        'metrics': evaluate(before, after, original),
        'raw_metrics': evaluate(before, raw, original) if local else None,
        'metric_note': 'Pixelunterschiede; keine Identitätsmessung. Regionen aus Originalmaske.',
    }
    (output / 'run.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    (output / 'review.md').write_text(
        '# Visuelle Bewertung\n\n'
        'Status: noch nicht bewertet. Skala: 0 unverändert, 1 gering, 2 deutlich, 3 stark.\n\n'
        '| Bereich | Wert | Beobachtung |\n| --- | --- | --- |\n'
        '| Haut/Textur | | |\n| Identität/Gesichtseindruck | | |\n| left-eye (Klasse 4) | | |\n| right-eye (Klasse 5) | | |\n'
        '| Oberlippe | | |\n| Unterlippe | | |\n| Mundinnenraum/Zähne | | |\n'
        '\nEntscheidung: [ ] weiter zu Maskenänderungen [ ] Einschränkung untersuchen [ ] abbrechen\n'
        '\nBegründung: …\n', encoding='utf-8')
    print(f'{output}: {metadata["mode"]}, {elapsed:.1f} s', flush=True)
    return after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--samples', nargs='+', type=int, choices=range(4), help='Offizielle Paare, z.B. 0 1 2 3')
    parser.add_argument('--image', type=Path)
    parser.add_argument('--mask', type=Path, help='Optional: MaskGAN-Klassen-PNG. Sonst automatisch Facer aus --image.')
    parser.add_argument('--target-mask', type=Path, help='Erst nach Bewertung der Rekonstruktion verwenden')
    parser.add_argument('--nose-width', type=float, default=1.0, help='1.0 Rekonstruktion, z.B. 0.8 schmaler / 1.2 breiter')
    parser.add_argument('--feature', choices=list(FEATURE_CLASSES), default='nose', help='Einzelnes Merkmal wählen. Lippen und Augen werden immer lokal übernommen.')
    parser.add_argument('--lip-width', type=float, default=1.0, help='Breite der ausgewählten Lippe: 0.5–1.5; 1.0 unverändert.')
    parser.add_argument('--lip-height', type=float, default=1.0, help='Dicke der ausgewählten Lippe: 0.5–1.5; Wachstum vom Mund weg.')
    parser.add_argument('--eye-width', type=float, default=1.0, help='Breite des ausgewählten Auges: 0.5–1.5; 1.0 unverändert.')
    parser.add_argument('--eye-height', type=float, default=1.0, help='Höhe des ausgewählten Auges: 0.5–1.5; 1.0 unverändert.')
    parser.add_argument('--eye-shift-y', type=int, default=0, help='Vertikale Verschiebung bei 512 × 512: negativ nach oben, positiv nach unten (-32..32).')
    parser.add_argument('--local', action='store_true', help='Nur das ausgewählte Merkmal übernehmen; bei Lippen und Augen automatisch aktiv.')
    parser.add_argument('--local-margin', type=int, default=6, help='Zusätzlicher Rand in Pixeln bei 512 × 512; Standard 6.')
    parser.add_argument('--local-feather', type=int, default=3, help='Weicher Übergang (Blur-Radius) in Pixeln; Standard 3, 0 für harte Kante.')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42], help='Zum Vergleich z.B. --seeds 42 123; MaskGAN erwartet gleiche Ergebnisse')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output', type=Path, default=Path('data/maskgan/results'))
    args = parser.parse_args()
    if args.samples and (args.image or args.mask or args.target_mask):
        parser.error('--samples kann nicht mit eigenen Eingaben kombiniert werden.')
    if not args.samples and not args.image:
        parser.error('--image data/segmentation_test/DEIN_BILD.png angeben.')
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error('Seeds müssen verschieden sein und in 0..2**32-1 liegen.')
    if not 0.5 <= args.nose_width <= 1.5:
        parser.error('--nose-width muss zwischen 0.5 und 1.5 liegen.')
    if not 0.5 <= args.lip_width <= 1.5 or not 0.5 <= args.lip_height <= 1.5:
        parser.error('--lip-width und --lip-height müssen zwischen 0.5 und 1.5 liegen.')
    if args.feature not in LIP_CLASSES and (args.lip_width != 1 or args.lip_height != 1):
        parser.error('Für Lippen --feature upper-lip oder --feature lower-lip wählen.')
    if args.feature != 'nose' and args.nose_width != 1:
        parser.error('Nur ein Merkmal pro Lauf ändern; --nose-width bei Lippen/Augen weglassen.')
    if not 0.5 <= args.eye_width <= 1.5 or not 0.5 <= args.eye_height <= 1.5 or not -32 <= args.eye_shift_y <= 32:
        parser.error('Augenfaktoren müssen in 0.5..1.5 liegen; --eye-shift-y in -32..32.')
    if args.feature not in EYE_CLASSES and (args.eye_width != 1 or args.eye_height != 1 or args.eye_shift_y != 0):
        parser.error('Für Augen --feature left-eye oder --feature right-eye wählen.')
    if args.target_mask and (args.nose_width != 1 or args.lip_width != 1 or args.lip_height != 1 or
                             args.eye_width != 1 or args.eye_height != 1 or args.eye_shift_y != 0):
        parser.error('--target-mask oder Größen-/Verschiebungsparameter verwenden, nicht beides.')
    if args.threads < 1:
        parser.error('--threads muss positiv sein.')
    if not 0 <= args.local_margin <= 64 or not 0 <= args.local_feather <= 32:
        parser.error('--local-margin muss in 0..64 und --local-feather in 0..32 liegen.')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint fehlt: {args.checkpoint}; siehe src/maskgan/README.md.')
    torch.set_num_threads(args.threads)
    seed_everything(args.seeds[0])
    model = MaskGAN(args.checkpoint, args.device)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    cases = [(SAMPLES / f'{i}.jpg', SAMPLES / f'{i}.png', f'sample_{i}') for i in args.samples] if args.samples else [(args.image, args.mask, args.image.stem)]
    for image, mask, name in cases:
        if not image.is_file():
            parser.error(f'Bild fehlt: {image}')
        # Prepare once for all seeds: segmentation must not become a confounding factor.
        labels = load_mask(mask) if mask else segment_image(prepare_image(image)[0], args.device)
        case_output = args.output / stamp / name
        images = []
        for seed in args.seeds:
            images.append(run_case(model, image, mask, case_output / f'seed_{seed}',
                                   args.target_mask, seed=seed, original_labels=labels,
                                   nose_width=args.nose_width, local=args.local,
                                   margin=args.local_margin, feather=args.local_feather,
                                   feature=args.feature, lip_width=args.lip_width, lip_height=args.lip_height,
                                   eye_width=args.eye_width, eye_height=args.eye_height, eye_shift_y=args.eye_shift_y))
        if len(images) > 1:
            comparisons = {f'{args.seeds[0]}_vs_{seed}': compare_images(images[0], result)
                           for seed, result in zip(args.seeds[1:], images[1:])}
            (case_output / 'seed_comparison.json').write_text(
                json.dumps(comparisons, indent=2, allow_nan=False), encoding='utf-8')
            panel = Image.new('RGB', (512 * len(images), 540), 'white')
            draw = ImageDraw.Draw(panel)
            for i, (seed, result) in enumerate(zip(args.seeds, images)):
                draw.text((i * 512 + 10, 7), f'Seed {seed}', fill='black')
                panel.paste(result, (i * 512, 28))
            panel.save(case_output / 'seed_comparison.png')
            print('Seedvergleich:', comparisons, flush=True)


if __name__ == '__main__':
    main()
