import json

import numpy as np

from vunroll.io.frames import load_frames


def test_load_frames_roundtrip(tmp_path):
    stack = (np.arange(3 * 4 * 5, dtype=np.uint16) * 1000).reshape(3, 4, 5)
    np.save(tmp_path / "frames_uint16.npy", stack)
    meta = {"stack": "frames_uint16.npy", "scale": 1 / 65535, "shape": [3, 4, 5]}
    (tmp_path / "meta.json").write_text(json.dumps(meta))

    fs = load_frames(tmp_path)
    assert len(fs) == 3 and fs.shape == (3, 4, 5)
    a, b = fs.pair(1)
    assert a.dtype == np.float32
    np.testing.assert_allclose(b, stack[2] / 65535, rtol=1e-6)
    assert len(list(fs.pairs())) == 2
