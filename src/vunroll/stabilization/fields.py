"""Smooth local fields: interpolation of sparse displacements, sampling, composition with an affine.

Shared by flowlock and by the NCC baseline stages. Coordinates are (y, x); a field F is a
backward displacement: output(p) = input(p + F(p)).
"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def fit_field(rows, shape, bandwidth=100.0, max_shift=8.0):
    """Gaussian normalized convolution of sparse displacements, tapered without support."""
    rows = np.asarray(rows, float).reshape(-1, 4)
    h, w = shape
    field = np.zeros((2, h, w), np.float32)
    rows = rows[np.isfinite(rows).all(1) & (np.linalg.norm(rows[:, :2], axis=1) <= max_shift)]
    if len(rows) < 10:
        return field, False
    # Coarse grid keeps regularization inexpensive; spatial support decays smoothly.
    scale = 8
    gh, gw = (h + scale - 1) // scale, (w + scale - 1) // scale
    weights = np.zeros((gh, gw))
    values = np.zeros((2, gh, gw))
    iy = np.clip(np.rint(rows[:, 2] / scale).astype(int), 0, gh - 1)
    ix = np.clip(np.rint(rows[:, 3] / scale).astype(int), 0, gw - 1)
    np.add.at(weights, (iy, ix), 1)
    for k in range(2):
        np.add.at(values[k], (iy, ix), rows[:, k])
    den = gaussian_filter(weights, bandwidth / scale, mode="constant")
    for k in range(2):
        num = gaussian_filter(values[k], bandwidth / scale, mode="constant")
        values[k] = num / np.maximum(den, 1e-12) * np.minimum(den / 0.02, 1)
    yy, xx = np.indices(shape, dtype=np.float32)
    for k in range(2):
        field[k] = map_coordinates(values[k], [yy / scale, xx / scale], order=1, mode="nearest")
    # Reject folds/extreme local strain rather than render an unsafe map.
    dy_y, dy_x = np.gradient(field[0])
    dx_y, dx_x = np.gradient(field[1])
    jac = (1 + dy_y) * (1 + dx_x) - dy_x * dx_y
    if jac.min() < 0.5 or jac.max() > 1.5:
        return np.zeros_like(field), False
    return field, True


def sample(image, field, order=1):
    yy, xx = np.indices(image.shape, dtype=np.float32)
    y, x = yy + field[0], xx + field[1]
    valid = (y >= 0) & (y <= image.shape[0] - 1) & (x >= 0) & (x <= image.shape[1] - 1)
    return map_coordinates(image, [y, x], order=order, mode="constant", cval=0), valid


def compose_affine_field(affine, local_field):
    """Return displacement for affine(p + local_field(p)), in (y, x).

    Compose coordinates before rendering so original pixels are sampled once.
    This helper is shared by local refinement and later stabilization stages.
    """
    field = np.asarray(local_field)
    matrix = np.asarray(affine)
    if field.ndim != 3 or field.shape[0] != 2 or matrix.shape != (3, 3):
        raise ValueError("expected a (2,H,W) field and (3,3) affine")
    yy, xx = np.indices(field.shape[1:], dtype=np.float32)
    y, x = yy + field[0], xx + field[1]
    return np.stack(
        [
            matrix[0, 0] * y + matrix[0, 1] * x + matrix[0, 2] - yy,
            matrix[1, 0] * y + matrix[1, 1] * x + matrix[1, 2] - xx,
        ]
    )
