"""Load the precomputed flow baseline for the whole roll.

Produced by ``scripts/run_flow_roll.py`` (one ``pairs_XXX_YYY.npz`` per block).
Everything is stored at half resolution; displacements and uncertainties are
in full-resolution frame pixels.

    from vunroll.io.flow import load_flow
    fl = load_flow("data/flow/restitch_borderlock")
    p = fl.pair(104)        # dict for the pair 104 -> 105
    p["flow"]               # (2, H/2, W/2) float32, (dy, dx), full-res px
    p["reliable"]           # bool: not a character and predicted error < 1 px
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np


@dataclass
class FlowRoll:
    blocks: list[tuple[int, int, str]]
    _cache: dict

    def _block(self, n: int):
        for a, b, path in self.blocks:
            if a <= n <= b:
                if path not in self._cache:
                    self._cache.clear()
                    z = np.load(path)
                    self._cache[path] = {k: z[k] for k in z.files}
                return self._cache[path], n - a
        raise KeyError(f"pair {n} not computed")

    @property
    def pairs(self) -> list[int]:
        return [n for a, b, _ in self.blocks for n in range(a, b + 1)]

    def pair(self, n: int, max_unc: float = 1.0) -> dict:
        d, i = self._block(n)
        out = {
            "flow": d["flow"][i].astype(np.float32),
            "unc_dy": d["unc_dy"][i].astype(np.float32),
            "unc_dx": d["unc_dx"][i].astype(np.float32),
            "characters": d["characters"][i],
            "global_shift": d["global_shift"][i],
        }
        out["reliable"] = ~out["characters"] & (out["unc_dy"] < max_unc) & (out["unc_dx"] < max_unc)
        return out


def load_flow(directory: str) -> FlowRoll:
    blocks = []
    for path in sorted(glob.glob(os.path.join(directory, "pairs_*.npz"))):
        a, b = os.path.basename(path)[6:-4].split("_")
        blocks.append((int(a), int(b), path))
    if not blocks:
        raise FileNotFoundError(f"no pairs_*.npz in {directory}")
    return FlowRoll(blocks=blocks, _cache={})
