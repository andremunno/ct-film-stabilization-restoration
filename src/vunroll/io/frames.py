"""Load the exported frame stack (the shared interface between all branches).

Every method in this repository (stabilisation, optical flow, restoration)
reads frames through ``load_frames``, never from the MP4 videos: those are
downscaled, 8-bit and H.264-compressed, and compression changes from frame to
frame look like motion.

The stack is produced by ``scripts/export_frames.py`` from the unrolled strip.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class FrameStack:
    """Frames in playback order, positive image, values in [0, 1].

    ``raw`` is a read-only uint16 memmap of shape (N, H, W); index it and call
    ``to_float`` (or use ``frame`` / ``pair``) to get float32 data.
    """

    raw: np.ndarray
    meta: dict
    scale: float

    def __len__(self) -> int:
        return self.raw.shape[0]

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.raw.shape)

    def to_float(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, np.float32) * np.float32(self.scale)

    def frame(self, i: int) -> np.ndarray:
        """Frame ``i`` as float32 (H, W) in [0, 1]."""
        return self.to_float(self.raw[i])

    def pair(self, i: int, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Consecutive frames (i, i + step), the input of every pairwise method."""
        return self.frame(i), self.frame(i + step)

    def pairs(self, step: int = 1):
        """Iterate over (i, frame_i, frame_{i+step})."""
        for i in range(len(self) - step):
            yield (i, *self.pair(i, step))


def load_frames(directory: str | Path) -> FrameStack:
    """Open ``frames_uint16.npy`` + ``meta.json`` from an export directory."""
    d = Path(directory)
    meta = json.loads((d / "meta.json").read_text())
    raw = np.load(d / meta["stack"], mmap_mode="r")
    if list(raw.shape) != list(meta["shape"]):
        raise ValueError(f"stack shape {raw.shape} != meta {meta['shape']}")
    return FrameStack(raw=raw, meta=meta, scale=float(meta["scale"]))
