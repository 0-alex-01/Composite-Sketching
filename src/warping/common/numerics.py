"""Shared compact kernels and one-pass cubic image sampling."""
import numpy as np


def smootherstep(t):
    t = np.clip(t, 0, 1)
    return t**3 * (10 + t * (-15 + 6*t))


def kernel(distance):
    r = np.clip(distance, 0, 1)
    return (1-r)**4 * (4*r+1)


def cubic(t):
    """Keys cubic convolution (a=-0.5), exact at integer coordinates."""
    t = np.abs(t)
    return np.where(t <= 1, 1.5*t**3-2.5*t**2+1,
                    np.where(t < 2, -.5*t**3+2.5*t**2-4*t+2, 0))


def resample(pixels, sx, sy):
    height, width = pixels.shape[:2]
    ix = np.floor(sx).astype(int); iy = np.floor(sy).astype(int)
    output = np.zeros((*sx.shape, 3), dtype=float)
    for dy in (-1, 0, 1, 2):
        wy = cubic(sy-(iy+dy))
        for dx in (-1, 0, 1, 2):
            weight = wy*cubic(sx-(ix+dx))
            output += weight[..., None]*pixels[np.clip(iy+dy, 0, height-1),
                                               np.clip(ix+dx, 0, width-1)]
    return np.clip(np.rint(output), 0, 255).astype(np.uint8)


