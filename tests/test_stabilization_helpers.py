"""Regression checks for helpers shared by successive stabilization stages."""

import json

import numpy as np

from vunroll.flow.patch_ncc import filter_excluded, patch_shifts
from vunroll.stabilization.fields import compose_affine_field
from vunroll.stabilization.metrics import observed, summarize_pairs


def test_exclusion_footprints_include_edges_and_search_margin():
    mask = np.zeros((20, 30), bool)
    mask[0, 0] = True
    mask[10, 15] = True
    rows = np.array([[1, 2, 1, 1], [1, 2, 10, 12], [1, 2, 15, 25]])
    np.testing.assert_array_equal(filter_excluded(rows, mask, 3), rows[2:])
    assert filter_excluded(np.empty((0, 4)), mask, 3).shape == (0, 4)


def test_validation_grid_preserves_previous_observations():
    from scipy.ndimage import gaussian_filter

    image = gaussian_filter(np.random.default_rng(5).random((384, 480)), 2)
    image = ((image - image.min()) / np.ptp(image)).astype(np.float32)
    mask = np.zeros_like(image, bool)
    mask[150:200, 200:250] = True
    previous = {}
    for dy, dx, y, x in patch_shifts(image[13:, 17:], image[13:, 17:], 96, 24, 80, 4.0):
        y, x = int(y) + 13, int(x) + 17
        if not mask[y - 72 : y + 73, x - 72 : x + 73].any():
            previous[(y, x)] = np.array([dy, dx])
    current = observed(image, image, mask)
    assert current.keys() == previous.keys() and len(current) > 0
    for anchor in current:
        np.testing.assert_array_equal(current[anchor], previous[anchor])


def test_composed_affine_field_samples_affine_after_local_motion():
    yy, xx = np.indices((15, 20), dtype=np.float32)
    field = np.stack([0.01 * yy, -0.02 * xx])
    affine = np.array([[1.02, 0.03, 2], [-0.01, 0.99, -3], [0, 0, 1]])
    result = compose_affine_field(affine, field)
    for y, x in ((0, 0), (7, 12), (14, 19)):
        p = np.array([y, x])
        expected = (affine @ np.r_[p + field[:, y, x], 1])[:2] - p
        np.testing.assert_allclose(result[:, y, x], expected, atol=3e-6)


def test_pair_summary_uses_common_scored_rows_and_serializes_empty_groups():
    rows = [
        dict(affine_accepted=True, baseline_px=2.0, nonrigid_px=1.0),
        dict(affine_accepted=False, baseline_px=8.0, nonrigid_px=6.0),
        dict(affine_accepted=False, baseline_px=20.0),
    ]
    result = summarize_pairs(rows)
    assert result["all"] == dict(pairs=2, baseline_px=5.0, nonrigid_px=3.5)
    assert result["rejected"]["pairs"] == 1
    empty = summarize_pairs([])
    assert empty["accepted"] == dict(pairs=0, baseline_px=None, nonrigid_px=None)
    json.dumps(empty, allow_nan=False)
