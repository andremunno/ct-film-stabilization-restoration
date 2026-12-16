"""Single entry point of the frozen classical flow baseline.

``flow_pair(I0, I1)`` returns, for one consecutive pair of exported frames:

* ``flow``          (2, H, W) = (dy, dx), I0(y, x) ≈ I1(y + dy, x + dx), px
* ``unc_dy``, ``unc_dx``  predicted |error| of each component, px
* ``characters``    bool mask of moving characters (exclude for stabilisation)
* ``global_shift``  median background shift (patch NCC), px, or NaN

All settings come from ``configs/flow_baseline.json`` (TV-L1 λ=5, σ=2 px,
structure-texture; 4-indicator confidence model; character-mask thresholds).
Frames are the lossless export: positive image in [0, 1], full resolution.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vunroll.flow import classical as C
from vunroll.flow import confidence as K
from vunroll.flow.masks import CharacterMaskParams, character_mask
from vunroll.flow.patch_ncc import median_shift

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "flow_baseline.json"


def load_config(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or DEFAULT_CONFIG).read_text())


def tvl1_params(cfg: dict) -> C.TVL1Params:
    """TV-L1 settings of a config (the ``flow`` block without its ``method`` name)."""
    return C.TVL1Params(**{k: v for k, v in cfg["flow"].items() if k != "method"})


def half(a: np.ndarray) -> np.ndarray:
    """2x2 block mean (any-pooling for booleans) of the last two axes: the grid flows are stored on."""
    h, w = a.shape[-2:]
    a = a[..., : h // 2 * 2, : w // 2 * 2]
    blocks = a.reshape(*a.shape[:-2], h // 2, 2, w // 2, 2)
    return blocks.any(axis=(-3, -1)) if a.dtype == bool else blocks.mean(axis=(-3, -1))


def flow_pair(I0: np.ndarray, I1: np.ndarray, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    f = cfg["flow"]
    par = tvl1_params(cfg)
    I0 = I0.astype(np.float32)
    I1 = I1.astype(np.float32)
    fw = C.tvl1(I0, I1, par)
    bw = C.tvl1(I1, I0, par)

    c = cfg["confidence"]
    ind = K.indicators(
        I0, I1, fw, bw, sigma=f["sigma"], st=f["structure_texture"], st_weight=f["st_weight"], rho=c["rho"]
    )
    out = {"flow": fw}
    for comp in ("dy", "dx"):
        w = c["weights"][comp]
        logu = w["bias"] + sum(w[k] * np.log(ind[k] + 1e-6) for k in c["indicators"])
        out[f"unc_{comp}"] = np.exp(logu).astype(np.float32)

    m = cfg["character_mask"]
    out["characters"] = character_mask(I0, I1, CharacterMaskParams(**m))
    gs = median_shift(I0, I1)
    out["global_shift"] = np.full(2, np.nan) if gs is None else np.asarray(gs, float)
    return out
