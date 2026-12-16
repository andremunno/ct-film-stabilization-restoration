"""The command-line pipeline end to end on a small synthetic film: no data needed."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates

from vunroll.io.frames import load_frames

ROOT = Path(__file__).resolve().parents[1]
H, W, PAD, CUT, N = 300, 400, 40, 5, 8  # frame size, margin, first frame of shot 2, frames


def run(script, *args):
    subprocess.run([sys.executable, ROOT / "scripts" / script, *map(str, args)], check=True, cwd=ROOT)


def write_stack(folder, stack, pad=0):
    folder.mkdir()
    np.save(folder / "frames_uint16.npy", stack)
    meta = {
        "stack": "frames_uint16.npy",
        "shape": stack.shape,
        "scale": 1 / 65535,
        "pad": {"y": pad, "x": pad},
    }
    (folder / "meta.json").write_text(json.dumps(meta))


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    """Two shots of a fixed textured background shaken by a few pixels per frame."""
    out, rng = tmp_path_factory.mktemp("film"), np.random.default_rng(1)
    scenes = []
    for _ in range(2):
        scene = sum(w * gaussian_filter(rng.random((H + 200, W + 200)), s) * s for w, s in ((1, 3), (1.5, 9)))
        scenes.append((scene - scene.min()) / np.ptp(scene))
    yy, xx = np.mgrid[-PAD : H + PAD, -PAD : W + PAD].astype(float)
    frames = []
    for n in range(N):
        y = yy + 3 * np.sin(1.3 * n) + np.sin(xx / 90 + n) + 100
        x = xx + 2 * np.cos(n) + 100
        image = map_coordinates(scenes[n >= CUT], [y, x], order=1) + rng.normal(0, 0.01, yy.shape)
        frames.append(np.uint16(np.clip(image, 0, 1) * 65535))
    stack = np.stack(frames)
    write_stack(out / "padded", stack, PAD)
    write_stack(out / "frames", stack[:, PAD:-PAD, PAD:-PAD])
    return out


def test_flow_stabilization_and_restoration_input(film):
    stab = film / "stabilized"
    run("run_flow_roll.py", "--frames", film / "frames", "--out", film / "flow")
    common = (
        "--frames",
        film / "frames",
        "--flow",
        film / "flow",
        "--source",
        film / "padded",
        "--out",
        stab,
    )
    run("stabilize_flow.py", "all", *common)
    run("stabilize_flow.py", "render", *common)

    plan = json.loads((stab / "plan.json").read_text())
    assert plan["cuts_after"] == [CUT - 1] and plan["shots"] == [[0, CUT], [CUT, N]]
    raw, stable = load_frames(film / "frames"), load_frames(stab)
    assert np.load(stab / "valid_masks.npy").mean() > 0.999

    def change(stack):  # mean difference of consecutive frames within the shots
        blurred = [gaussian_filter(stack.frame(k), 2) for k in range(N)]
        return np.mean([np.abs(blurred[k + 1] - blurred[k]).mean() for k in range(N - 1) if k != CUT - 1])

    assert change(stable) < 0.2 * change(raw)

    args = ("--stack", stab, "--plan", stab / "plan.json")
    run("restoration/prepare_mambaofr.py", "frames", *args, "--out", film / "png")
    run("restoration/prepare_mambaofr.py", "flows", *args, "--out", film / "flows", "--stop", CUT)
    shot = film / "png" / "mickey" / f"shot_000_{CUT - 1:03d}" / "frames"
    assert cv2.imread(str(shot / "00000000.png"), cv2.IMREAD_GRAYSCALE).shape == (H, W)
    assert len(list((film / "flows").glob("pair_*.npz"))) == CUT - 1  # no flow across the cut

    run("restoration/roll_metrics.py", "--input", film / "png" / "mickey", "--out", film / "metrics.json")
    assert json.loads((film / "metrics.json").read_text())["summary"]["input"]["defects_left"] < 1
