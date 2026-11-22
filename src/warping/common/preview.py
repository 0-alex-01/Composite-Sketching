"""Three-panel before/geometry/after UI with debounced parameter updates."""
from dataclasses import replace
import time
import numpy as np
from PIL import ImageDraw
from .deformation import warp_regions


def region_box(regions, size):
    points = np.concatenate([np.asarray(r['points']) for r in regions.values()])
    margin = max(np.ptp(np.asarray(r['points']), axis=0).max() for r in regions.values())*.4
    return (max(0, int(points[:, 0].min()-margin)), max(0, int(points[:, 1].min()-margin)),
            min(size[0], int(points[:, 0].max()+margin)), min(size[1], int(points[:, 1].max()+margin)))


def overlay(image, regions, spec, metrics=None):
    picture = image.copy(); draw = ImageDraw.Draw(picture)
    for name, region in regions.items():
        points = [tuple(p) for p in region['points']]
        outline = [points[i] for i in spec.outline]
        draw.line(outline+[outline[0]], fill='cyan', width=2)
        for index, (x, y) in enumerate(points):
            draw.ellipse((x-2, y-2, x+2, y+2), fill='cyan')
            draw.text((x+3, y+2), str(index), fill='cyan')
        for x, y in region.get('fixed_points', []):
            draw.rectangle((x-1, y-1, x+1, y+1), fill='yellow')
        for polygon in region.get('protected_polygons', []):
            boundary = [tuple(p) for p in polygon]
            draw.line(boundary+[boundary[0]], fill='yellow', width=2)
        if metrics and name in metrics['effective_geometry']:
            actual = metrics['effective_geometry'][name]
            if actual.get('motion_scale', 1.) < .999:
                requested = [tuple(p) for p in actual['requested_target_points']]
                line = [requested[i] for i in spec.outline]
                draw.line(line+[line[0]], fill='orange', width=2)
            target = [tuple(p) for p in actual['target_points']]
            line = [target[i] for i in spec.outline]
            draw.line(line+[line[0]], fill='magenta', width=2)
            for a, b in zip(points, target):
                draw.line((a, b), fill='red', width=1)
    return picture


def tune(image, regions, edits, spec, *, auto_limit=True):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons
    current = dict(edits); annotations = {n: dict(r) for n, r in regions.items()}
    names = list(current)
    fig, axes = plt.subplots(1, 3, figsize=(18, 10))
    fig.subplots_adjust(top=.93, bottom=.58, wspace=.08)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].imshow(image); axes[0].set_title('Original – unverändert')
    geometry_artist = axes[1].imshow(overlay(image, regions, spec))
    axes[1].set_title('Geometrie: Cyan vorher / Magenta Ergebnis\nOrange: angefordert, falls begrenzt')
    result_artist = axes[2].imshow(image)
    state = {'active': names[0], 'loading': False, 'pending': False,
             'valid': False, 'accepted': False, 'last_key': None}
    controls = spec.parameter_type.CONTROLS
    characteristic = min(np.ptp(np.asarray(regions[n]['points']), axis=0).max() for n in names)
    sliders = {}
    rows = max(7, (len(controls)+1)//2)
    row_step = min(.05, .31/max(1, rows-1))
    for i, control in enumerate(controls):
        column, row = i//rows, i%rows
        factor = characteristic if control.unit == 'px' else 1
        initial = getattr(current[names[0]], control.name)
        slider = Slider(fig.add_axes([.15+column*.47, .5-row*row_step, .28, min(.023, row_step*.65)]), control.label,
                        min(initial, control.low*factor), max(initial, control.high*factor), valinit=initial)
        sliders[control.name] = slider
    reach = Slider(fig.add_axes([.61, .15, .29, .023]), 'Einflussbereich', .75, 1.8,
                   valinit=annotations[names[0]].get('support_scale', 1.))
    radio = RadioButtons(fig.add_axes([.02, .035, .14, .08]), names)
    together = CheckButtons(fig.add_axes([.2, .04, .2, .065]), ['Beide gleich einstellen'], [True]) if len(names)>1 else None
    status = fig.text(.02, .008, '', fontsize=9)
    timer = fig.canvas.new_timer(interval=140); timer.single_shot = True

    def selected_names():
        return names if together and together.get_status()[0] else [state['active']]

    def set_crop():
        box = region_box({state['active']: annotations[state['active']]}, image.size)
        for ax in axes:
            ax.set_xlim(box[0], box[2]); ax.set_ylim(box[3], box[1])

    def render():
        timer.stop(); state['pending'] = False
        key = (state['active'], tuple(current.items()), tuple((n, annotations[n].get('support_scale', 1.)) for n in names))
        if key == state['last_key']:
            return
        start = time.perf_counter()
        try:
            result, _, metrics = warp_regions(image, annotations, current, spec, auto_limit=auto_limit)
            result_artist.set_data(result)
            geometry_artist.set_data(overlay(image, annotations, spec, metrics))
            actual = metrics['effective_geometry'][state['active']]
            scale = actual.get('motion_scale', metrics['motion_scale'])
            axes[2].set_title(f'Ziel → Ergebnis: Breite {actual["requested_width_ratio"]:.2f} → {actual["width_ratio"]:.2f}×\n'
                              f'Höhe {actual["requested_height_ratio"]:.2f} → {actual["height_ratio"]:.2f}×\n'
                              f'Stärke {scale*100:.0f}% – {actual["mean_landmark_motion_px"]:.1f} px mittlere Bewegung')
            sides = ', '.join(f'{n}: {s*100:.0f}%' for n, s in metrics.get('region_motion_scales', {}).items())
            status.set_text(f'{"Angewandt" if scale >= .999 else "Begrenzt – Orange zeigt die nicht erreichte Zielkontur"}'
                            f' | {sides}'
                            f' | {(time.perf_counter()-start)*1000:.0f} ms')
            status.set_color('black' if scale >= .999 else 'darkorange')
            state['valid'] = True; state['last_key'] = key
        except ValueError as error:
            result_artist.set_data(image); axes[2].set_title('Einstellung nicht angewandt')
            status.set_text(str(error)); status.set_color('firebrick')
            state['valid'] = False; state['last_key'] = None
        fig.canvas.draw_idle()

    def schedule():
        state['valid'] = False; state['pending'] = True
        status.set_text('Aktualisierung nach kurzer Pause oder beim Loslassen …')
        status.set_color('black'); timer.stop(); timer.start(); fig.canvas.draw_idle()

    def change(_):
        if state['loading']:
            return
        try:
            values = {name: float(slider.val) for name, slider in sliders.items()}
            proposals = {n: replace(current[n], **values) for n in selected_names()}
            current.update(proposals)
            for name in selected_names():
                annotations[name]['support_scale'] = float(reach.val)
            schedule()
        except ValueError as error:
            state['valid'] = False; state['pending'] = False; timer.stop()
            status.set_text(str(error)); status.set_color('firebrick'); fig.canvas.draw_idle()

    def switch(name):
        state['active'] = name; state['loading'] = True
        for key, slider in sliders.items():
            slider.set_val(getattr(current[name], key))
        reach.set_val(annotations[name].get('support_scale', 1.))
        state['loading'] = False; set_crop(); render()

    def accept(_):
        if state['pending']:
            render()
        if state['valid']:
            state['accepted'] = True; timer.stop(); plt.close(fig)

    def reset(_):
        for name in selected_names():
            current[name] = spec.parameter_type()
        switch(state['active'])

    def release(_):
        if state['pending']:
            render()

    for slider in sliders.values():
        slider.on_changed(change)
    reach.on_changed(change); radio.on_clicked(switch)
    timer.add_callback(render); fig.canvas.mpl_connect('button_release_event', release)
    accept_button = Button(fig.add_axes([.81, .04, .16, .055]), 'Übernehmen')
    reset_button = Button(fig.add_axes([.68, .04, .11, .055]), 'Neutral')
    accept_button.on_clicked(accept); reset_button.on_clicked(reset)
    set_crop(); render(); plt.show(); timer.stop()
    if not state['accepted']:
        raise ValueError('Vorschau abgebrochen; nichts gespeichert.')
    return annotations, current
