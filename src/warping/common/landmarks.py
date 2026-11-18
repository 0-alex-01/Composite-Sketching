"""Interactive feature annotations shared by nose, lips and ears."""
import numpy as np
from .model import validate_region


def select_regions(image, names, spec):
    import matplotlib.pyplot as plt
    regions = {}
    for name in names:
        fig, ax = plt.subplots(figsize=(12, 9)); ax.imshow(image)
        points = []
        for index, label in enumerate(spec.labels):
            ax.set_title(f'{spec.title} / {name}: {index+1}/{len(spec.labels)} – {label}\nFenster schließen = Abbrechen')
            fig.canvas.draw_idle()
            chosen = plt.ginput(1, timeout=0)
            if not chosen:
                plt.close(fig)
                raise ValueError('Markierung abgebrochen.')
            points.append([float(chosen[0][0]), float(chosen[0][1])])
            ax.plot(*chosen[0], 'r+'); ax.text(*chosen[0], str(index), color='cyan')
        plt.close(fig)
        region = {'points': points, 'support_scale': 1., 'annotation_source': 'manual'}
        validate_region(region, spec, image.size)
        regions[name] = region
    return regions
