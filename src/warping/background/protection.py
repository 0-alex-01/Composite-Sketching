"""Image-bound polygons, reusable by all common feature editors."""
import json
import numpy as np
from ..common.model import polygon_area, self_intersects


def validate_polygons(polygons, size):
    if not isinstance(polygons, list) or not polygons:
        raise ValueError('Mindestens ein Schutzpolygon erforderlich.')
    for polygon in polygons:
        p = np.asarray(polygon, dtype=float)
        if (p.ndim != 2 or p.shape[1] != 2 or len(p) < 3
                or not np.isfinite(p).all() or (p < 0).any() or (p >= size).any()):
            raise ValueError('Schutzpolygon: mindestens drei endliche Punkte innerhalb des Bildes.')
        if abs(polygon_area(p)) < 1 or self_intersects(p):
            raise ValueError('Schutzpolygon ist zu klein oder kreuzt sich.')
    return polygons


def select_polygons(image, count):
    import matplotlib.pyplot as plt
    polygons = []
    for index in range(count):
        fig, ax = plt.subplots(figsize=(12, 9))
        ax.imshow(image)
        ax.set_title(f'Schutzpolygon {index+1}/{count}: Rand umlaufend anklicken; Enter beendet; Schließen bricht ab')
        chosen = plt.ginput(n=-1, timeout=0)
        open_window = plt.fignum_exists(fig.number)
        plt.close(fig)
        if not open_window:
            raise ValueError('Schutzmarkierung abgebrochen.')
        polygon = [[float(x), float(y)] for x, y in chosen]
        validate_polygons([polygon], image.size)
        polygons.append(polygon)
    return polygons


def load_protection(path, image):
    from ..common.editor import fingerprint
    recipe = json.loads(path.read_text(encoding='utf-8-sig'))
    if recipe.get('schema_version') != 1 or recipe.get('feature') != 'background':
        raise ValueError('Ungültiges Schutzrezept.')
    if recipe.get('image_sha256') != fingerprint(image) or recipe.get('image_size') != list(image.size):
        raise ValueError('Schutzrezept gehört zu einem anderen Originalbild.')
    return validate_polygons(recipe['protected_polygons'], image.size)
