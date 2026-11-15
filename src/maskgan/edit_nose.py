"""Change only the width of a MaskGAN nose label; removed nose becomes skin."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from .labels import load_mask


def edit_nose(labels, factor):
    if not 0.5 <= factor <= 1.5:
        raise ValueError('Faktor muss zwischen 0.5 und 1.5 liegen.')
    nose = labels == 2
    ys, xs = np.where(nose)
    if not len(xs):
        raise ValueError('Keine Nase (Klasse 2) in der Maske.')
    left, right, top, bottom = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    width = max(1, round((right - left) * factor))
    center = (left + right) / 2
    new_left = round(center - width / 2)
    if new_left < 0 or new_left + width > labels.shape[1]:
        raise ValueError('Die neue Nase würde den Bildrand überschreiten.')
    resized = np.array(Image.fromarray(nose[top:bottom, left:right]).resize(
        (width, bottom - top), Image.Resampling.NEAREST))
    proposed = np.zeros_like(nose)
    proposed[top:bottom, new_left:new_left + width] = resized
    if np.any(proposed & ~np.isin(labels, [1, 2])):
        raise ValueError('Neue Nase würde andere Klassen als Haut/Nase überschreiben.')
    result = labels.copy()
    result[nose] = 1
    result[proposed] = 2
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--factor', type=float, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve() or args.output.exists():
        parser.error('Eine neue Ausgabedatei wählen; Original bleibt erhalten.')
    result = edit_nose(load_mask(args.input), args.factor)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(args.output, format='PNG')
    print(args.output)


if __name__ == '__main__':
    main()
