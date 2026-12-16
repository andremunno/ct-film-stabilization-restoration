"""Scene-wise slow orientation recovery from overlapping background NCC links."""

import numpy as np
from scipy.ndimage import map_coordinates


def rotation_angle(transform):
    """Polar-rotation angle in degrees for a (y,x) affine linear block."""
    a = np.asarray(transform)[:2, :2]
    return float(np.degrees(np.arctan2(a[1, 0] - a[0, 1], a[0, 0] + a[1, 1])))


def rotation_about_center(angle_degrees, shape):
    """Backward sampling rotation; positive angle matches source-to-moving NCC."""
    angle = np.radians(angle_degrees)
    c, s = np.cos(angle), np.sin(angle)
    r = np.array([[c, -s], [s, c]])
    center = (np.asarray(shape, dtype=float) - 1) / 2
    m = np.eye(3)
    m[:2, :2] = r
    m[:2, 2] = center - r @ center
    return m


def orientation_trend(
    length, edges, *, smoothness=100.0, huber_deg=0.15, max_angle_deg=1.5, max_step_deg=0.05
):
    """Fit a smooth angle path to (i,j,angle_deg,weight) graph edges.

    Second differences regularize the *estimated unwanted orientation*. This
    path is canceled, not retained as a smoothed output trajectory. The scene
    mean sets the arbitrary orientation gauge. Missing edges are interpolated
    by the smoothness prior, never treated as zero observed rotation.
    """
    if not isinstance(length, (int, np.integer)) or length < 0:
        raise ValueError("Length must be a nonnegative integer")
    parameters = np.array([smoothness, huber_deg, max_angle_deg, max_step_deg], float)
    if not np.isfinite(parameters).all() or np.any(parameters <= 0):
        raise ValueError("Finite positive regularization and bounds required")
    edge = np.asarray(edges, float)
    if edge.size == 0:
        return np.zeros(length)
    if edge.ndim != 2 or edge.shape[1] != 4 or not np.isfinite(edge).all():
        raise ValueError("Edges must be finite (N,4) rows")
    if np.any(edge[:, :2] != np.floor(edge[:, :2])):
        raise ValueError("Graph endpoints must be integer frame indices")
    i = edge[:, 0].astype(int)
    j = edge[:, 1].astype(int)
    if np.any(i < 0) or np.any(j >= length) or np.any(j <= i):
        raise ValueError("Invalid graph endpoints")
    if not np.isfinite(edge).all() or np.any(edge[:, 3] <= 0):
        raise ValueError("Edges must be finite with positive weights")
    if length < 3 or len(edge) < 3:
        return np.zeros(length)
    incidence = np.zeros((len(edge), length))
    incidence[np.arange(len(edge)), i] = -1
    incidence[np.arange(len(edge)), j] = 1
    d2 = np.diff(np.eye(length), n=2, axis=0)
    penalty = smoothness * d2.T @ d2 + np.ones((length, length)) / length + np.eye(length) * 1e-8
    weights = edge[:, 3].copy()
    theta = np.zeros(length)
    for _ in range(6):
        theta = np.linalg.solve(
            incidence.T @ (weights[:, None] * incidence) + penalty, incidence.T @ (weights * edge[:, 2])
        )
        error = abs(incidence @ theta - edge[:, 2])
        weights = edge[:, 3] * np.minimum(1, huber_deg / np.maximum(error, 1e-12))
    theta -= theta.mean()
    scale = min(
        1.0,
        max_angle_deg / max(np.max(abs(theta)), 1e-12),
        max_step_deg / max(np.max(abs(np.diff(theta))), 1e-12),
    )
    return theta * scale


def compose_rotation_field(rotation, previous):
    """Compose output rotation -> previous local map, yielding a backward field."""
    yy, xx = np.indices(previous.shape[1:], dtype=np.float32)
    y = rotation[0, 0] * yy + rotation[0, 1] * xx + rotation[0, 2]
    x = rotation[1, 0] * yy + rotation[1, 1] * xx + rotation[1, 2]
    result = np.stack([y - yy, x - xx])
    for k in range(2):
        result[k] += map_coordinates(previous[k], [y, x], order=1, mode="nearest")
    return result
