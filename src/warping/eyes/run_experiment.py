"""Select eye anchors interactively or reuse a JSON file; no models required."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.warping.common.artifacts import run_path, provenance
from .geometry import warp_eye


def tune_preview(image, points, shift_x, shift_y, method):
    """Optional live crop preview; closing without Apply cancels the run."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button
    points = dict(points)
    radius = float(points['support_radius'])
    fig, axes = plt.subplots(1, 2, figsize=(12, 7))
    fig.subplots_adjust(bottom=.3)
    x, y = points['outer_corner']
    for ax in axes:
        ax.set_xlim(max(0, x-radius*2), min(image.width, x+radius*2))
        ax.set_ylim(min(image.height, y+radius*2), max(0, y-radius*2))
    axes[0].imshow(image); axes[0].set_title('Original')
    artist = axes[1].imshow(image)
    limit = radius*.45
    sliders = [Slider(fig.add_axes([.2, .2, .6, .03]), 'X (px)', -limit, limit, valinit=shift_x),
               Slider(fig.add_axes([.2, .14, .6, .03]), 'Y (px)', -limit, limit, valinit=shift_y),
               Slider(fig.add_axes([.2, .08, .6, .03]), 'Umgebung', radius*.75, radius*2, valinit=radius)]
    state = {'accepted': False, 'valid': False}

    def update(_=None):
        points['support_radius'] = float(sliders[2].val)
        try:
            result, _, metrics = warp_eye(image, points, shift_x=sliders[0].val,
                                          shift_y=sliders[1].val, method=method)
            artist.set_data(result)
            actual = metrics['effective_shift']
            axes[1].set_title(f'Tatsächlich: x={actual[0]:.2f}, y={actual[1]:.2f} px')
            state['valid'] = True
        except ValueError as error:
            axes[1].set_title(str(error), fontsize=9)
            state['valid'] = False
        fig.canvas.draw_idle()

    def accept(_):
        if state['valid']:
            state['accepted'] = True
            plt.close(fig)

    for slider in sliders:
        slider.on_changed(update)
    button = Button(fig.add_axes([.82, .02, .15, .05]), 'Übernehmen')
    button.on_clicked(accept)
    update()
    plt.show()
    if not state['accepted']:
        raise ValueError('Vorschau ohne Übernehmen geschlossen; kein Ergebnis gespeichert.')
    return points, float(sliders[0].val), float(sliders[1].val)


def select_points(image):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(image)
    titles = ['1/5: Äußerer Augenwinkel', '2/5: Innerer Augenwinkel',
              '3/5: Iriszentrum', '4/5: Irisrand (ganze Iris schützen)',
              '5/5: Rand der beweglichen Umgebung (Abstand zum äußeren Winkel)']
    clicks = []
    for title in titles:
        ax.set_title(title + '\nLinksklick setzen; Fenster schließen zum Abbrechen')
        fig.canvas.draw_idle()
        click = plt.ginput(1, timeout=0)
        if not click:
            plt.close(fig)
            raise ValueError('Punktauswahl abgebrochen.')
        clicks.append(np.array(click[0]))
        ax.plot(*click[0], 'r+')
    plt.close(fig)
    return {'outer_corner': clicks[0].tolist(), 'inner_corner': clicks[1].tolist(),
            'iris_center': clicks[2].tolist(),
            'iris_radius': float(np.linalg.norm(clicks[3]-clicks[2])),
            'support_radius': float(np.linalg.norm(clicks[4]-clicks[0]))}


def preview(image, points, shift_x, shift_y):
    picture = image.copy()
    draw = ImageDraw.Draw(picture)
    for key, color in [('outer_corner', 'red'), ('inner_corner', 'yellow'), ('iris_center', 'cyan')]:
        x, y = points[key]
        draw.ellipse((x-2, y-2, x+2, y+2), fill=color)
    for key, radius, color in [('iris_center', points['iris_radius'], 'cyan'),
                               ('outer_corner', points['support_radius'], 'yellow')]:
        x, y = points[key]
        if key == 'outer_corner':
            x += shift_x; y += shift_y
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=1)
    x, y = points['outer_corner']
    draw.line((x, y, x+shift_x, y+shift_y), fill='red', width=2)
    return picture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--select', action='store_true', help='Fünf Punkte im Bild anklicken')
    group.add_argument('--points', type=Path, help='points.json eines vorherigen Laufs')
    parser.add_argument('--shift-y', type=float, default=-3, help='Pixel der Originalauflösung; negativ = oben')
    parser.add_argument('--shift-x', type=float, default=0)
    parser.add_argument('--method', choices=['smooth', 'legacy'], default='smooth')
    parser.add_argument('--preview', action='store_true', help='Live-Vorschau mit Reglern vor dem Speichern')
    parser.add_argument('--compare-legacy', action='store_true', help='Zusätzlich bisherigen Warp mit identischen Punkten berechnen')
    parser.add_argument('--output', type=Path, help='Eigener Ausgabeordner')
    parser.add_argument('--diagnostics', action='store_true', help='Masken, Auswahl und Detailbilder speichern')
    args = parser.parse_args()
    with Image.open(args.image) as opened:
        image = ImageOps.exif_transpose(opened).convert('RGB')
    try:
        if args.select:
            points = select_points(image)
        else:
            points = json.loads(args.points.read_text(encoding='utf-8'))
        fingerprint = hashlib.sha256(image.tobytes()).hexdigest()
        if 'image_rgb_sha256' in points and points['image_rgb_sha256'] != fingerprint:
            raise ValueError('Punktdatei gehört zu einem anderen Bild.')
        if 'image_size' in points and points['image_size'] != list(image.size):
            raise ValueError('Bildabmessungen passen nicht zur Punktdatei.')
        if args.preview:
            points, args.shift_x, args.shift_y = tune_preview(image, points, args.shift_x, args.shift_y, args.method)
        result, mask, metrics = warp_eye(image, points, shift_y=args.shift_y, shift_x=args.shift_x, method=args.method)
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    folder = run_path(args.output, 'single-point-eyes', args.image)
    folder.mkdir(parents=True, exist_ok=False)
    points.update(image_size=list(image.size), image_rgb_sha256=fingerprint)
    (folder/'points.json').write_text(json.dumps(points, indent=2), encoding='utf-8')
    if args.diagnostics:
        image.save(folder/'original.png')
    result.save(folder/'result.png')
    if args.diagnostics:
        mask.save(folder/'edit_mask.png')
    actual_x, actual_y = metrics['effective_shift']
    if args.diagnostics:
        preview(image, points, actual_x, actual_y).save(folder/'selection.png')
    diff = np.abs(np.array(image).astype(np.int16)-np.array(result).astype(np.int16))
    difference = Image.fromarray(np.clip(diff*4, 0, 255).astype(np.uint8))
    if args.diagnostics:
        difference.save(folder/'difference_x4.png')
    panel = Image.new('RGB', (image.width*3, image.height+28), 'white')
    draw = ImageDraw.Draw(panel)
    for i, (label, picture) in enumerate([('Original', image), ('Warping', result), ('Difference x4', difference)]):
        draw.text((i*image.width+8, 7), label, fill='black')
        panel.paste(picture, (i*image.width, 28))
    panel.save(folder/'comparison.png')
    # Enlarged eye crops make local artifacts and the effective motion visible.
    x, y = points['outer_corner']; r = points['support_radius']*1.6
    box = (max(0, int(x-r)), max(0, int(y-r)), min(image.width, int(x+r)), min(image.height, int(y+r)))
    crops = [('Original', image), (f'{args.method}: dx={actual_x:.2f}, dy={actual_y:.2f}', result)]
    if args.compare_legacy:
        try:
            baseline, _, baseline_metrics = warp_eye(image, points, shift_y=args.shift_y, shift_x=args.shift_x, method='legacy')
            baseline.save(folder/'legacy_result.png')
            (folder/'legacy_run.json').write_text(json.dumps(baseline_metrics, indent=2), encoding='utf-8')
            crops.insert(1, (f'Legacy: dx={args.shift_x:.2f}, dy={args.shift_y:.2f}', baseline))
        except ValueError as error:
            (folder/'legacy_rejected.txt').write_text(str(error), encoding='utf-8')
    crop_size = ((box[2]-box[0])*2, (box[3]-box[1])*2)
    crop_panel = Image.new('RGB', (crop_size[0]*len(crops), crop_size[1]+28), 'white')
    crop_draw = ImageDraw.Draw(crop_panel)
    for i, (title, picture) in enumerate(crops):
        crop_draw.text((i*crop_size[0]+5, 7), title, fill='black')
        crop_panel.paste(picture.crop(box).resize(crop_size, Image.Resampling.NEAREST), (i*crop_size[0], 28))
    if args.diagnostics:
        crop_panel.save(folder/'eye_comparison.png')
    metadata = {'image': str(args.image.resolve()),
                'resolution': list(image.size), 'shift_x_px': args.shift_x, 'shift_y_px': args.shift_y,
                'points': points, 'source': provenance(), **metrics}
    (folder/'run.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    print(folder)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
