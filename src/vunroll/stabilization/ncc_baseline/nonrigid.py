"""Smooth bounded local motion from background NCC; coordinates are (y,x)."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from vunroll.flow.patch_ncc import filter_excluded, patch_shifts
from vunroll.stabilization.fields import fit_field, sample


def estimate_local(reference, moving, excluded, config=None):
    cfg = config or dict(
        patch_size=64,
        search_radius=12,
        step=48,
        image_sigma=3.0,
        peak=0.8,
        bandwidth=100.0,
        max_shift=8.0,
        min_patches=10,
    )
    rows = patch_shifts(
        reference,
        moving,
        cfg["patch_size"],
        cfg["search_radius"],
        cfg["step"],
        cfg["image_sigma"],
        peak=cfg["peak"],
    )
    radius = cfg["patch_size"] // 2 + cfg["search_radius"]
    rows = filter_excluded(rows, excluded, radius)
    field, ok = fit_field(rows, reference.shape, bandwidth=cfg["bandwidth"], max_shift=cfg["max_shift"])
    if len(rows) < cfg["min_patches"]:
        field[:] = 0
        ok = False
    return field, ok, len(rows)


def recover_rejected(reference, moving, excluded, previous, config):
    """Estimate incremental motion after carrying previous field; compose backward maps.

    Local neighbor consensus filters isolated false matches. Unknown links remain
    explicit failures if support, spatial extent, or map geometry is inadequate.
    """
    carried, support = sample(moving, previous)
    moving_excluded, _ = sample(excluded.astype(np.float32), previous, order=0)
    mask = excluded | (moving_excluded > 0.5) | ~support
    p, r, step = config["patch_size"], config["search_radius"], config["step"]
    rows = patch_shifts(reference, carried, p, r, step, config["image_sigma"], peak=config["peak"])
    radius = p // 2 + r
    rows = filter_excluded(rows, mask, radius)
    rows = rows[np.linalg.norm(rows[:, :2], axis=1) <= config["max_shift"]]
    count = len(rows)
    if count < config["min_patches"]:
        return previous.copy(), False, count
    _, neighbors = cKDTree(rows[:, 2:]).query(rows[:, 2:], k=min(7, count))
    consensus = np.median(rows[neighbors, :2], axis=1)
    rows = rows[np.linalg.norm(rows[:, :2] - consensus, axis=1) <= config["consensus_px"]]
    if (
        len(rows) < config["min_patches"]
        or np.min(np.ptp(rows[:, 2:], axis=0) / np.array(reference.shape)) < 0.2
    ):
        return previous.copy(), False, len(rows)
    # A well-supported translation remains defined between measured patches;
    # taper only the local departures from that shared motion.
    translation = np.median(rows[:, :2], axis=0) if config.get("global_translation", True) else np.zeros(2)
    residual = rows.copy()
    residual[:, :2] -= translation
    increment, ok = fit_field(
        residual, reference.shape, bandwidth=config["bandwidth"], max_shift=2 * config["max_shift"]
    )
    increment += translation[:, None, None]
    if not ok:
        return previous.copy(), False, len(rows)
    # F_new(p) = delta(p) + F_previous(p + delta(p)).
    yy, xx = np.indices(reference.shape, dtype=np.float32)
    field = increment.copy()
    for k in range(2):
        field[k] += map_coordinates(
            previous[k], [yy + increment[0], xx + increment[1]], order=1, mode="nearest"
        )
    a, b = np.gradient(field[0])
    c, d = np.gradient(field[1])
    jac = (1 + a) * (1 + d) - b * c
    if (
        not np.isfinite(field).all()
        or jac.min() < 0.5
        or jac.max() > 1.5
        or np.linalg.norm(field, axis=0).max() > config["max_total_shift"]
    ):
        return previous.copy(), False, len(rows)
    return field, True, len(rows)
