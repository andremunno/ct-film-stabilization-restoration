"""Shared ground-truth-free validation; fitting uses a different NCC grid."""

import numpy as np

from vunroll.flow.patch_ncc import filter_excluded, patch_shifts


def observed(image0, image1, excluded):
    """Background shifts on the fixed validation grid, indexed by (y, x).

    This is a consistency proxy, not ground-truth error. Keep its grid fixed
    across implementations so pairwise comparisons can intersect anchors.
    """
    rows = patch_shifts(image0[13:, 17:], image1[13:, 17:], 96, 24, 80, 4.0)
    rows[:, 2:] += [13, 17]
    rows = filter_excluded(rows, excluded, radius=72)
    return {(int(y), int(x)): np.array([dy, dx]) for dy, dx, y, x in rows}


def summarize_pairs(records, keys=("baseline_px", "nonrigid_px"), flag_key="affine_accepted"):
    """Median of pair-level scores for all/accepted/rejected groups.

    Missing/unevaluable pairs are excluded, and empty groups serialize as
    JSON null rather than nonstandard NaN. All metrics share the same pairs.
    """
    summary = {}
    for name, flag in (("all", None), ("accepted", True), ("rejected", False)):
        selected = [
            row
            for row in records
            if all(key in row and row[key] is not None for key in keys)
            and (flag is None or row[flag_key] == flag)
        ]
        summary[name] = {
            "pairs": len(selected),
            **{key: float(np.median([row[key] for row in selected])) if selected else None for key in keys},
        }
    return summary
