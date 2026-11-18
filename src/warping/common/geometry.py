"""Signed distances for protected image regions."""
import numpy as np


def polygon_distance(x, y, polygon):
    """Signed distance to a closed polygon: positive inside, negative outside."""
    inside = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=bool)
    distance = np.full(inside.shape, np.inf)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = b-a
        t = np.clip(((x-a[0])*edge[0]+(y-a[1])*edge[1])/max(float(edge@edge), 1e-12), 0, 1)
        distance = np.minimum(distance, np.hypot(x-a[0]-t*edge[0], y-a[1]-t*edge[1]))
        if abs(edge[1]) > 1e-12:
            inside ^= ((a[1] > y) != (b[1] > y)) & (x < a[0]+(y-a[1])*edge[0]/edge[1])
    return np.where(inside, distance, -distance)


