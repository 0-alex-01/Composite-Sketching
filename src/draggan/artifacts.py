"""Compact results with visible AI Generated watermark and pre-watermark metrics."""
from pathlib import Path
import tempfile

import numpy as np
from PIL import ImageDraw

from src.dragdiffusion.experiment import comparison, write_json


def mark(image):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    text = 'AI Generated'
    box = draw.textbbox((0, 0), text)
    width, height = box[2]-box[0]+8, box[3]-box[1]+8
    x, y = max(0, image.width-width-4), max(0, image.height-height-4)
    draw.rectangle((x, y, image.width-4, image.height-4), fill='black')
    draw.text((x+4, y+2), text, fill='white')
    return image


def save_result(folder, recipe, image, mask, result, metadata):
    if result.mode != 'RGB' or result.size != image.size:
        raise ValueError('Backend muss ein RGB-Bild in Arbeitsauflösung liefern.')
    folder = Path(folder)
    if folder.exists():
        raise ValueError('Ergebnisordner existiert; nichts überschrieben.')
    difference = np.abs(np.asarray(image).astype(np.int16)-np.asarray(result).astype(np.int16))
    outside = np.asarray(mask) == 0
    metadata = dict(metadata, mean_absolute_difference=float(difference.mean()),
                    outside_mask_mean_absolute_difference=float(difference[outside].mean()) if outside.any() else None,
                    watermark='AI Generated; metrics and difference computed before watermark')
    panel = comparison(image, result)
    panel.paste(mark(result), (image.width, 28))
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temporary:
        staged = Path(temporary)/'result'; staged.mkdir()
        mark(result).save(staged/'result.png'); panel.save(staged/'comparison.png')
        write_json(staged/'edit.json', recipe); write_json(staged/'run.json', metadata)
        staged.rename(folder)
    return folder
