"""The simulated CT gives back the strip that was wound up (experiments/simulated_ct.py)."""

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))


@pytest.mark.skipif(not shutil.which("cc"), reason="needs a C compiler")
def test_scan_returns_the_strip():
    simulated_ct = pytest.importorskip("simulated_ct")
    rng = np.random.default_rng(0)
    rows = 8 * (simulated_ct.H + 2 * simulated_ct.PAD)
    strip = cv2.GaussianBlur(rng.random((rows, 4), np.float32), (1, 0), 0.01, sigmaY=8)
    strip = (strip - strip.min()) / np.ptp(strip)
    seen = simulated_ct.scan(strip, 0, rng)
    for a, b in zip(strip[200:-200].T, seen[200:-200].T):
        assert np.corrcoef(a, b)[0, 1] > 0.98
