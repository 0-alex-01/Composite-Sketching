"""Compare prompt outputs without downloading models: python -m src.compare_images --help."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageOps


def load_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGBA')


def compare_images(first, second, *, threshold=0, mask=None):
    """Measure RGB(A) differences; threshold is a per-channel intensity in 0..255.

    Pixels count as changed when any channel differs by more than threshold.
    An optional binary image mask selects pixels with values greater than zero.
    Images must have the same dimensions; no resizing or alignment is performed.
    """
    if not 0 <= threshold <= 255:
        raise ValueError('Der Schwellwert muss zwischen 0 und 255 liegen.')
    if first.size != second.size:
        raise ValueError(f'Unterschiedliche Bildgrößen: {first.size} und {second.size}.')
    # Include alpha only when transparency is present, keeping RGB metrics intuitive.
    a = np.asarray(first.convert('RGBA'), dtype=np.int16)
    b = np.asarray(second.convert('RGBA'), dtype=np.int16)
    if np.all(a[..., 3] == 255) and np.all(b[..., 3] == 255):
        a, b = a[..., :3], b[..., :3]
    selected = np.ones(a.shape[:2], dtype=bool)
    if mask is not None:
        if mask.size != first.size:
            raise ValueError('Maske und Bilder müssen dieselbe Größe haben.')
        selected = np.asarray(mask.convert('L')) > 0
    if not selected.any():
        raise ValueError('Die Maske wählt keine Pixel aus.')
    delta = np.abs(a - b)[selected]
    mse = float(np.mean(delta.astype(np.float64) ** 2))
    return {
        'identical': bool(np.all(delta == 0)),
        'pixels_compared': int(selected.sum()),
        'threshold': threshold,
        'changed_pixels_percent': float(np.mean(np.any(delta > threshold, axis=1)) * 100),
        'mean_absolute_difference': float(delta.mean()),
        'max_difference': int(delta.max()),
        'rmse': float(np.sqrt(mse)),
        'psnr_db': float(10 * np.log10(255 ** 2 / mse)) if mse else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description='Zwei Prompt-Ergebnisse pixelweise vergleichen.')
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('--threshold', type=int, default=0,
                        help='Toleranz pro Farbkanal (0–255), Standard: 0 (jede Änderung).')
    parser.add_argument('--mask', type=Path, help='Bildmaske: helle Pixel auswählen, Schwarz ignorieren.')
    parser.add_argument('--diff', type=Path, help='Verstärktes Differenzbild speichern.')
    parser.add_argument('--json', action='store_true', help='Kennzahlen als JSON ausgeben.')
    args = parser.parse_args(argv)
    try:
        first, second = load_image(args.first), load_image(args.second)
        mask = load_image(args.mask) if args.mask else None
        result = compare_images(first, second, threshold=args.threshold, mask=mask)
        if args.diff:
            # Maximum across RGBA also makes alpha-only differences visible.
            delta = np.asarray(ImageChops.difference(first, second)).max(axis=2)
            if mask is not None:
                delta = np.where(np.asarray(mask.convert('L')) > 0, delta, 0)
            diff = ImageOps.autocontrast(Image.fromarray(delta))
            args.diff.parent.mkdir(parents=True, exist_ok=True)
            diff.save(args.diff)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print('Pixelidentisch im Vergleichsbereich: ' + ('ja' if result['identical'] else 'nein'))
        print(f"Verglichene Pixel: {result['pixels_compared']}")
        print(f"Geänderte Pixel (Toleranz {args.threshold}): {result['changed_pixels_percent']:.4f} %")
        print(f"Mittlere absolute Abweichung (0–255): {result['mean_absolute_difference']:.4f}")
        print(f"Maximale Abweichung (0–255): {result['max_difference']}")
        print(f"RMSE: {result['rmse']:.4f}")
        psnr = result['psnr_db']
        print('PSNR: ' + (f'{psnr:.2f} dB' if psnr is not None else 'unendlich (identisch)'))


if __name__ == '__main__':
    main()
