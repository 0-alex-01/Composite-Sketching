"""Interactive parameter editing; every preview is rendered from the original."""
from dataclasses import replace
import numpy as np
from PIL import Image, ImageDraw

from .deformation import warp_eyes


def overlay(image, eyes, metrics=None):
    picture = image.copy(); draw = ImageDraw.Draw(picture)
    for name, eye in eyes.items():
        points = [tuple(p) for p in eye['contour']]
        draw.line(points+[points[0]], fill='cyan', width=2)
        for index, point in enumerate(points):
            x, y = point
            draw.ellipse((x-2, y-2, x+2, y+2), fill='cyan')
            draw.text((x+3, y+2), str(index), fill='cyan')
        x, y = eye['iris_center']; radius = eye['iris_radius']
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline='yellow', width=1)
        draw.text((points[0][0], min(p[1] for p in points)-20), name, fill='white')
        for x, y in eye.get('fixed_points', []):
            draw.rectangle((x-1, y-1, x+1, y+1), fill='yellow')
        if metrics and name in metrics['effective_geometry']:
            actual = metrics['effective_geometry'][name]
            if actual.get('motion_scale', 1.) < .999:
                requested = [tuple(p) for p in actual['requested_target_contour']]
                draw.line(requested+[requested[0]], fill='orange', width=2)
            target = [tuple(p) for p in actual['target_contour']]
            draw.line(target+[target[0]], fill='magenta', width=2)
            for a, b in zip(points, target):
                draw.line((a, b), fill='red', width=1)
    return picture


def eye_box(eyes, size):
    coordinates = np.concatenate([np.asarray(eye['contour']) for eye in eyes.values()])
    margin = max(np.linalg.norm(np.asarray(e['contour'])[4]-np.asarray(e['contour'])[0]) for e in eyes.values())*.35
    return (max(0, int(coordinates[:, 0].min()-margin)), max(0, int(coordinates[:, 1].min()-margin)),
            min(size[0], int(coordinates[:, 0].max()+margin)), min(size[1], int(coordinates[:, 1].max()+margin)))


def tune(image, eyes, edits, *, auto_limit=True, initial_iris_mode=None):
    """Clean before/after comparison, explicit iris modes and debounced updates."""
    import time
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons

    # The form-editing preview starts free unless protection was explicitly
    # requested. Existing gaze/size instructions need the follow mode.
    mode = initial_iris_mode or ('follow' if any(
        p.gaze_x or p.gaze_y or p.iris_scale != 1 for p in edits.values()) else 'free')
    current = {name: replace(p, iris_mode=mode) for name, p in edits.items()}
    fig, axes = plt.subplots(1, 3, figsize=(18, 10))
    fig.subplots_adjust(top=.93, bottom=.58, wspace=.08)
    fig.suptitle('Größe und Öffnungsfaktoren multiplizieren sich. Lidhebung: positiv nach oben. '
                 'Irisschutz kann die Lidöffnung begrenzen.', fontsize=10)
    box = eye_box(eyes, image.size)
    for ax in axes:
        ax.set_xlim(box[0], box[2]); ax.set_ylim(box[3], box[1])
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].imshow(image); axes[0].set_title('Original – unverändert')
    geometry_artist = axes[1].imshow(overlay(image, eyes))
    axes[1].set_title('Geometrie: Cyan vorher / Magenta Ergebnis\nOrange: angefordert, falls begrenzt')
    artist = axes[2].imshow(image)
    names = list(edits); active = names[0]
    first_width = min(np.linalg.norm(np.asarray(eyes[n]['contour'])[4]-np.asarray(eyes[n]['contour'])[0]) for n in names)
    gaze_limit = min(eyes[n]['iris_radius'] for n in names)*.3
    specifications = [
        ('tilt_deg', 'Neigung (Grad)', -20, 20), ('width', 'Breite', .65, 1.4),
        ('opening', 'Öffnung gesamt', .5, 1.5), ('upper_lid', 'Öffnung oben', .5, 1.5),
        ('lower_lid', 'Öffnung unten', .5, 1.5), ('upper_curve', 'Oberlid heben', -.08, .08),
        ('lower_curve', 'Unterlid heben', -.08, .08), ('inner_lift', 'Innenwinkel', -.12, .12),
        ('outer_lift', 'Außenwinkel', -.12, .12), ('shift_x', 'X (px)', -first_width*.25, first_width*.25),
        ('shift_y', 'Y (px)', -first_width*.25, first_width*.25),
        ('spacing', 'Abstand (px/Auge)', -first_width*.2, first_width*.2),
        ('iris_scale', 'Irisgröße', .8, 1.2), ('gaze_x', 'Blick X (px)', -gaze_limit, gaze_limit),
        ('gaze_y', 'Blick Y (px)', -gaze_limit, gaze_limit),
        ('size', 'Augengröße', .8, 1.25)]
    sliders = {}
    state = {'active': active, 'loading': False, 'accepted': False, 'valid': False,
             'pending': False, 'last_key': None}
    for i, (key, label, low, high) in enumerate(specifications):
        column, row = i//8, i%8
        initial = getattr(current[active], key)
        slider = Slider(fig.add_axes([.14+column*.47, .5-row*.044, .29, .021]), label,
                        min(low, initial), max(high, initial), valinit=initial)
        sliders[key] = slider
    radio = RadioButtons(fig.add_axes([.02, .025, .12, .09]), names)
    together = CheckButtons(fig.add_axes([.16, .04, .19, .065]),
                           ['Beide gleich einstellen'], [len(names)>1])
    iris_labels = ['Frei (Form)', 'Mitführen (Iris)', 'Fixiert (Iris)']
    modes = ['free', 'follow', 'fixed']
    mode_radio = RadioButtons(fig.add_axes([.37, .025, .18, .09]), iris_labels,
                              active=modes.index(mode))
    status = fig.text(.02, .008, '', fontsize=9)
    timer = fig.canvas.new_timer(interval=140)
    timer.single_shot = True

    def selected_names():
        return names if together.get_status()[0] else [state['active']]

    def render():
        timer.stop(); state['pending'] = False
        key = (state['active'], tuple((n, p) for n, p in current.items()))
        if key == state['last_key']:
            return
        start = time.perf_counter()
        try:
            result, _, metrics = warp_eyes(image, eyes, current, auto_limit=auto_limit)
            artist.set_data(result)
            geometry_artist.set_data(overlay(image, eyes, metrics))
            effective = metrics['effective_geometry'][state['active']]
            scale = effective.get('motion_scale', metrics['motion_scale'])
            axes[2].set_title(f'Ziel → Ergebnis: Breite {effective["requested_width_ratio"]:.2f} → {effective["measured_width_ratio"]:.2f}×\n'
                              f'Öffnung {effective["requested_opening_ratio"]:.2f} → {effective["measured_opening_ratio"]:.2f}×\n'
                              f'Neigung {effective["measured_tilt_change_deg"]:+.1f}° – Stärke {scale*100:.0f}%')
            elapsed = (time.perf_counter()-start)*1000
            message = 'Angewandt' if scale >= .999 else 'Begrenzt: Orange zeigt die nicht erreichte Zielkontur'
            sides = ', '.join(f'{n}: {s*100:.0f}%' for n, s in metrics.get('region_motion_scales', {}).items())
            status.set_text(f'{message} | {sides} | Iris: {current[state["active"]].iris_mode} | {elapsed:.0f} ms')
            status.set_color('black' if scale >= .999 else 'darkorange')
            state['valid'] = True; state['last_key'] = key
        except ValueError as error:
            # Never leave an earlier successful result labelled as the new edit.
            artist.set_data(image)
            axes[2].set_title('Einstellung nicht angewandt')
            status.set_text(str(error)); status.set_color('firebrick')
            state['valid'] = False; state['last_key'] = None
        fig.canvas.draw_idle()

    def schedule():
        state['valid'] = False; state['pending'] = True
        status.set_text('Vorschau wird nach kurzer Pause oder beim Loslassen aktualisiert …')
        status.set_color('black')
        timer.stop(); timer.start(); fig.canvas.draw_idle()

    def enable_iris_controls():
        enabled = current[state['active']].iris_mode != 'fixed'
        for key in ('iris_scale', 'gaze_x', 'gaze_y'):
            sliders[key].set_active(enabled)
            sliders[key].ax.set_alpha(1. if enabled else .35)

    def change(changed_key):
        if state['loading']:
            return
        changes = {key: float(slider.val) for key, slider in sliders.items()}
        targets = selected_names()
        # Moving an Iris control is itself an explicit instruction to carry the
        # iris; make this functional without a hidden incompatible free mode.
        if changed_key in ('iris_scale', 'gaze_x', 'gaze_y'):
            changes['iris_mode'] = 'follow'
        try:
            proposals = {n: replace(current[n], **changes) for n in targets}
            current.update(proposals)
            if 'iris_mode' in changes:
                state['loading'] = True
                mode_radio.set_active(modes.index('follow'))
                state['loading'] = False
            schedule()
        except ValueError as error:
            state['valid'] = False; state['pending'] = False; timer.stop()
            status.set_text(str(error)); status.set_color('firebrick'); fig.canvas.draw_idle()

    def switch(name):
        state['active'] = name; state['loading'] = True
        for key, slider in sliders.items():
            slider.set_val(getattr(current[name], key))
        mode_radio.set_active(modes.index(current[name].iris_mode))
        state['loading'] = False
        enable_iris_controls(); render()

    def change_mode(label):
        if state['loading']:
            return
        new_mode = modes[iris_labels.index(label)]
        for name in selected_names():
            resets = {} if new_mode == 'follow' else dict(iris_scale=1., gaze_x=0., gaze_y=0.)
            current[name] = replace(current[name], iris_mode=new_mode, **resets)
        state['loading'] = True
        for key in ('iris_scale', 'gaze_x', 'gaze_y'):
            sliders[key].set_val(getattr(current[state['active']], key))
        state['loading'] = False
        enable_iris_controls(); schedule()

    def accept(_):
        if state['pending']:
            render()
        if state['valid']:
            state['accepted'] = True; timer.stop(); plt.close(fig)

    def reset(_):
        from .parameters import EyeParameters
        for name in selected_names():
            current[name] = EyeParameters(iris_mode=current[name].iris_mode)
        switch(state['active'])

    def release(_):
        if state['pending']:
            render()

    for key, slider in sliders.items():
        slider.on_changed(lambda value, key=key: change(key))
    timer.add_callback(render)
    fig.canvas.mpl_connect('button_release_event', release)
    radio.on_clicked(switch); mode_radio.on_clicked(change_mode)
    button = Button(fig.add_axes([.81, .04, .16, .055]), 'Übernehmen')
    reset_button = Button(fig.add_axes([.68, .04, .11, .055]), 'Neutral')
    button.on_clicked(accept); reset_button.on_clicked(reset)
    enable_iris_controls(); render(); plt.show(); timer.stop()
    if not state['accepted']:
        raise ValueError('Vorschau abgebrochen; keine Dateien gespeichert.')
    return current
