"""Translate semantic classes by name, never by coincidental numeric IDs."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

MASKGAN_LABELS = (
    'background', 'skin', 'nose', 'eye_g', 'l_eye', 'r_eye', 'l_brow',
    'r_brow', 'l_ear', 'r_ear', 'mouth', 'u_lip', 'l_lip', 'hair', 'hat',
    'ear_r', 'neck_l', 'neck', 'cloth',
)
FACER_CELEBM_LABELS = (
    'background', 'neck', 'face', 'cloth', 'rr', 'lr', 'rb', 'lb', 're',
    'le', 'nose', 'imouth', 'llip', 'ulip', 'hair', 'eyeg', 'hat', 'earr', 'neck_l',
)
FACER_TO_MASKGAN = {
    'background': 0, 'face': 1, 'skin': 1, 'nose': 2, 'eyeg': 3,
    'le': 4, 're': 5, 'lb': 6, 'rb': 7, 'lr': 8, 'rr': 9,
    'imouth': 10, 'ulip': 11, 'llip': 12, 'hair': 13, 'hat': 14,
    'earr': 15, 'neck_l': 16, 'neck': 17, 'cloth': 18,
}


def validate_labels(labels, count=19):
    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('Erwartet: zweidimensionale Klassenkarte mit Integer-IDs.')
    if not labels.size or labels.min() < 0 or labels.max() >= count:
        raise ValueError(f'Klassen-IDs müssen in 0..{count - 1} liegen.')
    return labels


def convert_facer(labels, label_names=FACER_CELEBM_LABELS):
    labels = validate_labels(labels, len(label_names))
    unknown = set(label_names) - FACER_TO_MASKGAN.keys()
    if unknown:
        raise ValueError(f'Unbekannte Facer-Klassen: {sorted(unknown)}')
    lookup = np.array([FACER_TO_MASKGAN[name] for name in label_names], dtype=np.uint8)
    return lookup[labels]


def load_mask(path):
    with Image.open(path) as image:
        labels = np.array(image)  # Preserve palette indices; never convert a color preview to L.
    return validate_labels(labels).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description='Facer-Klassenkarte nach MaskGAN übersetzen.')
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--label-names', type=Path, help='JSON-Liste parser.label_names; Standard farl/celebm/448')
    parser.add_argument('--size', type=int, choices=[512], help='Klassenkarte explizit mit Nearest auf 512 × 512 skalieren')
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Eingabe und Ausgabe müssen verschiedene Dateien sein.')
    if args.input.suffix == '.pt':
        import torch
        labels = torch.load(args.input, map_location='cpu', weights_only=True).numpy()
    else:
        labels = load_mask(args.input)
    names = json.loads(args.label_names.read_text(encoding='utf-8')) if args.label_names else FACER_CELEBM_LABELS
    result = convert_facer(labels, names)
    image = Image.fromarray(result)
    if args.size:
        image = image.resize((args.size, args.size), Image.Resampling.NEAREST)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output, format='PNG')
    print(args.output)


if __name__ == '__main__':
    main()
