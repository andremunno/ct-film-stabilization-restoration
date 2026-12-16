"""flowlock on a film that can be shown: a public US military film of the 1950s.

The CT roll cannot be published, and its true motion is unknown. Here the same code and the same settings run on two
shots of the example clip of github.com/satoshiiizuka/siggraphasia2019_remastering:

  trucks  trucks crossing a desert, filmed and scanned with an unsteady picture. Used as it is ('native') and shaken.
          The true motion is unknown: the motion left is measured on the bushes in the foreground, where no truck passes.
  sign    a still sign, almost steady. Used 'shaken': every frame moved by a KNOWN map like those of the CT roll (slow
          drift, jitter, rotation, scale, a local wobble) plus noise, so the true error of a method can be computed.

    python experiments/public_film.py prepare --video a-bomb_blast_effects_part.mp4 --out data/public_film
    for s in native shaken; do
      python scripts/run_flow_roll.py  --frames data/public_film/$s --out data/public_film/flow_$s
      python scripts/stabilize_flow.py all --frames data/public_film/$s --source data/public_film/${s}_padded \\
          --flow data/public_film/flow_$s --out data/public_film/stab_$s
    done
    python experiments/public_film.py evaluate --out data/public_film
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from vunroll.io.frames import load_frames
from vunroll.stabilization.flowlock import Maps, render

SHOTS = ((44, 134), (134, 299))  # sign, trucks: frames of the clip
PICTURE = (8, 308, 10, 424)  # inside the dark edge of the film frame: y0, y1, x0, x1
ZOOM, PAD = 3, 80
H, W = 740, 1060  # size of the frames given to flowlock


def read_clip(path):
    """The two shots as uint8, without the frames that video conversion repeats (one in five)."""
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    shots = []
    for a, b in SHOTS:
        keep = [a] + [
            k for k in range(a + 1, b) if np.abs(frames[k].astype(int) - frames[k - 1]).mean() >= 0.4
        ]
        shots.append(np.stack([frames[k] for k in keep]))
    return shots


def smooth_walk(rng, n, rms, sigma):
    x = cv2.GaussianBlur(rng.normal(size=(1, n + 8 * sigma)), (0, 0), sigma)[0, 4 * sigma : 4 * sigma + n]
    x -= x.mean()
    return x * rms / x.std()


class Shake:
    """Known maps W_n(p) = A_n (p + g_n(p)): drift, jitter, rotation, scale and a smooth wobble."""

    def __init__(self, lengths, seed=0, centre=(H / 2, W / 2)):
        rng, self.A, self.wave = np.random.default_rng(seed), [], []
        for n in lengths:
            dy = smooth_walk(rng, n, 18.0, 12) + rng.normal(0, 2.0, n)
            dx = smooth_walk(rng, n, 8.0, 12) + rng.normal(0, 1.5, n)
            rot, scale = np.deg2rad(rng.normal(0, 0.08, n)), 1 + rng.normal(0, 0.002, n)
            for t in range(n):
                c, s = scale[t] * np.cos(rot[t]), scale[t] * np.sin(rot[t])
                lin = np.array([[c, -s], [s, c]])
                mid = np.array(centre)
                self.A.append((lin, mid - lin @ mid + (dy[t], dx[t])))
                self.wave.append((rng.normal(0, 1.5, 2), rng.uniform(0, 2 * np.pi, 2)))

    def __call__(self, n, p):
        (lin, shift), (amp, phase) = self.A[n], self.wave[n]
        y, x = p
        g = np.stack(
            [amp[0] * np.sin(2 * np.pi * x / 700 + phase[0]), amp[1] * np.sin(2 * np.pi * y / 500 + phase[1])]
        )
        return np.einsum("ij,j...->i...", lin, p + g) + shift.reshape(2, *[1] * (p.ndim - 1))


def save_stack(folder, stack, pad):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "frames_uint16.npy", stack)
    meta = {
        "stack": "frames_uint16.npy",
        "shape": list(stack.shape),
        "scale": 1 / 65535,
        "pad": {"y": pad, "x": pad},
    }
    (folder / "meta.json").write_text(json.dumps(meta))


def prepare(args):
    shots, out = read_clip(args.video), Path(args.out)
    lengths = [len(s) for s in shots]
    clip = np.concatenate(shots)
    y0, y1, x0, x1 = PICTURE
    shake, rng = Shake(lengths), np.random.default_rng(1)
    oy, ox = ((y1 - y0) * ZOOM - H) // 2, ((x1 - x0) * ZOOM - W) // 2
    grid = np.mgrid[-PAD : H + PAD, -PAD : W + PAD].astype(np.float64)
    for name in ("native", "shaken"):
        padded = np.empty((len(clip), H + 2 * PAD, W + 2 * PAD), np.uint16)
        for n, frame in enumerate(clip):
            p = shake(n, grid) if name == "shaken" else grid
            big = cv2.resize(frame[y0:y1, x0:x1], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
            image = cv2.remap(
                big.astype(np.float32),
                (p[1] + ox).astype(np.float32),
                (p[0] + oy).astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            if name == "shaken":
                image = image + rng.normal(0, 6.5, image.shape)
            padded[n] = np.clip(np.rint(image * 257), 0, 65535)
        save_stack(out / f"{name}_padded", padded, PAD)
        save_stack(out / name, padded[:, PAD:-PAD, PAD:-PAD], 0)
    (out / "lengths.json").write_text(json.dumps(lengths))
    print(lengths, clip.shape)


def true_error(shake, maps, a, b):
    """Motion left in px: RMS over pixels and frames of W_n(B_n(p)) around its mean over the shot."""
    p = np.mgrid[20 : H - 20 : 20, 20 : W - 20 : 20].astype(np.float64)
    paths = []
    for n in range(a, b):
        q = p if maps is None else np.asarray(maps.coords(n))[:, 20 : H - 20 : 20, 20 : W - 20 : 20]
        paths.append(shake(n, np.asarray(q, np.float64)))
    e = np.stack(paths)
    e -= e.mean(0)
    return float(np.sqrt((e**2).sum(1).mean()))


class VidstabMaps:
    """The maps of vid.stab (ffmpeg) for a fixed camera; mode: 'tripod' or 'static'.

    vid.stab does not export them, so its transform is applied to two ramps, x and y, and one affine per
    frame is fitted to what comes out.
    """

    def __init__(self, stack, start, mode):
        n, h, w = stack.shape
        self.start, self.maps, self.size = start, [], (h, w)
        command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}"]
        command += ["-r", "24", "-i", "-"]
        y, x = np.mgrid[0:h, 0:w]
        ramps = [np.rint(30 + 200 * c / (c.max())).astype(np.uint8) for c in (y, x)]
        with tempfile.TemporaryDirectory() as d:
            tripod = f":tripod={n // 2}" if mode == "tripod" else ""
            detect = f"format=yuv420p,vidstabdetect=shakiness=10:accuracy=15{tripod}:result={d}/t.trf"
            raw = (stack >> 8).astype(np.uint8).tobytes()
            subprocess.run([*command, "-vf", detect, "-f", "null", "-"], input=raw, check=True)
            how = "tripod=1" if mode == "tripod" else "smoothing=0"
            apply = f"format=yuv420p,vidstabtransform=input={d}/t.trf:{how}:crop=black:optzoom=0,format=gray"
            self.apply = lambda frames: np.frombuffer(
                subprocess.run(
                    [*command, "-vf", apply, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                    input=frames.astype(np.uint8).tobytes(),
                    check=True,
                    capture_output=True,
                ).stdout,
                np.uint8,
            ).reshape(n, h, w)
            moved = [self.apply(np.repeat(r[None], n, 0)).astype(float) for r in ramps]
            self.video = self.apply(stack >> 8)
        s = np.s_[4:-4:6]
        points = np.stack([y[s, s], x[s, s], np.ones_like(y[s, s])], -1).reshape(-1, 3)
        for k in range(n):
            rows = []
            for image, size in zip(moved, (h - 1, w - 1)):
                inside = (cv2.erode(image[k].astype(np.uint8), np.ones((9, 9))) > 25)[s, s].ravel()
                value = (image[k][s, s].ravel() - 30) / 200 * size
                rows.append(np.linalg.lstsq(points[inside], value[inside], rcond=None)[0])
            self.maps.append(np.array(rows))

    def coords(self, n):
        y, x = np.indices(self.size, dtype=np.float64)
        m = self.maps[n - self.start]
        return np.stack([m[0, 0] * y + m[0, 1] * x + m[0, 2], m[1, 0] * y + m[1, 1] * x + m[1, 2]])


GROUND = (590, 90, 130, 90, 55)  # row, height and width of the patches, step along x, search range


def ground_motion(view, a, b, step=2, min_peak=0.6):
    """RMS motion in px of patches of the foreground from their mean position, and the share matched."""
    y0, h, w, dx, reach = GROUND
    smooth = lambda image: cv2.GaussianBlur(np.clip(image * 255, 0, 255).astype(np.float32), (0, 0), 2)
    columns, reference, rows = range(60, W - w - 60, dx), smooth(view((a + b) // 2)[0]), []
    for k in range(a, b, step):
        image, valid = view(k)
        image, row = smooth(image), []
        for x0 in columns:
            top, left = y0 - reach, max(0, x0 - reach)
            area = np.s_[top : min(H, y0 + h + reach), left : min(W, x0 + w + reach)]
            found = (np.nan, np.nan)
            if valid[area].mean() > 0.9:
                patch = reference[y0 : y0 + h, x0 : x0 + w]
                score = cv2.matchTemplate(image[area], patch, cv2.TM_CCOEFF_NORMED)
                _, peak, _, (x, y) = cv2.minMaxLoc(score)
                if peak > min_peak:
                    found = (y + top - y0, x + left - x0)
            row.append(found)
        rows.append(row)
    d = np.array(rows, float)
    d -= np.nanmean(d, 0)
    return {
        "ground_rms": float(np.sqrt(np.nanmean((d**2).sum(-1)))),
        "matched": float(np.isfinite(d[..., 0]).mean()),
    }


def evaluate(args):
    out, result = Path(args.out), {}
    lengths = json.loads((out / "lengths.json").read_text())
    n, shake = sum(lengths), Shake(lengths)
    edges = {"sign": (0, lengths[0]), "trucks": (lengths[0], n)}
    for name in ("native", "shaken"):
        source, stack, stab = (
            load_frames(out / f"{name}_padded"),
            load_frames(out / name).raw,
            out / f"stab_{name}",
        )
        z = np.load(stab / "transforms.npz")
        stages = {
            "input": Maps(np.repeat(np.eye(3)[None], n, 0), None, (H, W)),
            "chained": Maps(z["chained"], None, (H, W)),
            "path": Maps(z["output_to_input"], None, (H, W)),
            "full": Maps.load(stab / "transforms.npz", stab / "local_fields.npy", (H, W)),
        }
        result[name] = {"cuts_after": json.loads((stab / "plan.json").read_text())["cuts_after"]}
        for stage in (*stages, "vidstab_tripod", "vidstab_static"):
            row = {}
            for shot, (a, b) in edges.items():
                if stage in stages:
                    maps = stages[stage]
                    view = lambda k: render(source.frame(k), maps.coords(k), (PAD, PAD))  # noqa: B023
                else:
                    maps = VidstabMaps(np.asarray(stack[a:b]), a, stage.split("_")[1])
                    np.save(out / f"{stage}_{name}_{shot}.npy", maps.video)
                    view = lambda k: (maps.video[k - a] / 255, maps.video[k - a] > 0)  # noqa: B023
                if shot == "trucks":
                    row[shot] = ground_motion(view, a, b)
                elif name == "shaken":
                    row[shot] = {"true_rms": true_error(shake, None if stage == "input" else maps, a, b)}
            result[name][stage] = row
            print(name, stage, json.dumps(row), flush=True)
    (out / "result.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("prepare", "evaluate"))
    ap.add_argument("--video")
    ap.add_argument("--out", default="data/public_film")
    args = ap.parse_args()
    {"prepare": prepare, "evaluate": evaluate}[args.step](args)
