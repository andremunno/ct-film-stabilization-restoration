"""The whole pipeline on a film with a known clean version: damaged, wound up, scanned by a simulated CT, unrolled.

No CT scan of a film comes with its true motion and its clean version. So we make one from an open cartoon:

  clean     a shot of Big Buck Bunny (c) Blender Foundation, CC BY 3.0: a bird on a branch, still camera
  damage    dust, dirt, hairs and scratches cut from scans of empty 35 mm frames (Ivanova et al., Eurographics 2023,
            github.com/daniela997/FilmDamageSimulator, MIT); new ones in every frame. Neither the scratch templates
            of the training nor anything from the CT roll is used
  shake     every frame moved by a known map (public_film.Shake): slow drift, jitter, rotation, scale, a wobble
  CT        the strip is wound into a spiral; every slice is projected, gets photon noise, is reconstructed by
            filtered back-projection, and the strip is read back along the spiral

    python experiments/simulated_ct.py make --video bbb_1080p.mp4 --scans FilmDamageSimulator/scans --out data/simct
"""

import argparse
import ctypes
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from public_film import Shake, VidstabMaps, save_stack

from vunroll.flow import classical as C
from vunroll.flow.pipeline import half, load_config, tvl1_params
from vunroll.io.frames import load_frames
from vunroll.stabilization.flowlock import Maps, render

HERE = Path(__file__).resolve().parent
FIRST, COUNT = 379, 120  # frames of the 30 s clip: the bird, up to the cut where it is hit
H, W, PAD = 540, 960, 60  # frame given to flowlock, and the margin cut with it
SOURCE = (648, 1152)  # size of the film picture; the frame is its centre
MM = (10.26 * 648 / 1152, 10.26)  # the same on a 16 mm film: height (along the film), width
PITCH, EMULSION, CORE = (
    6.0,
    2.0,
    60.0,
)  # winding: distance of the turns, thickness of the image layer, core (px)
ANGLES, BASE, SILVER = (
    1000,
    0.15,
    0.85,
)  # projections; attenuation of the plastic, and of full black on top of it
BATCH = 16


def clean_frames(path):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, FIRST)
    grey = [cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY) for _ in range(COUNT)]
    return np.stack([cv2.resize(g, SOURCE[::-1], interpolation=cv2.INTER_AREA) for g in grey])


def load_scan(path):
    """Opacity of the annotated artefacts of one 36 x 24 mm scan, film running vertically, and px per mm."""
    scan = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    inside = np.zeros(scan.shape, np.uint8)
    for item in json.loads(path.with_suffix(".json").read_text()).values():
        if isinstance(item, dict) and len(item.get("points", ())) > 2:
            cv2.fillPoly(inside, [np.array([(q["x"], q["y"]) for q in item["points"]], np.int32)], 1)
    inside = cv2.dilate(inside, np.ones((5, 5), np.uint8))
    level = np.median(scan)
    opacity = np.clip((scan - level) / (160 - level), 0, 1) * inside
    return opacity.T, scan.shape[1] / 36


def damage(scans, rng):
    """A random piece of a random scan, as large as a 16 mm frame: opacity in [0, 1] and its sign."""
    opacity, per_mm = scans[rng.integers(len(scans))]
    h, w = (int(m * per_mm) for m in MM)
    y, x = (rng.integers(80, n - k - 80) for n, k in zip(opacity.shape, (h, w)))
    piece = opacity[y : y + h, x : x + w][:: rng.choice((-1, 1)), :: rng.choice((-1, 1))]
    piece = cv2.resize(piece.copy(), SOURCE[::-1], interpolation=cv2.INTER_AREA)
    _, labels = cv2.connectedComponents((piece > 0.05).astype(np.uint8))
    light = rng.random(labels.max() + 1) < 0.5  # dirt is dark; where the emulsion is gone, the film is light
    return piece, light[labels]


class Spiral:
    """Archimedean spiral r = CORE + PITCH t / 2 pi: where the strip lies in a slice."""

    def __init__(self, length):
        a = PITCH / (2 * np.pi)
        turn = np.linspace(0, (np.sqrt(CORE**2 + 2 * a * length) - CORE) / a * 1.002, 4 * length)
        self.r = CORE + a * turn
        step = np.hypot(np.diff(self.r), np.diff(turn) * (self.r[1:] + self.r[:-1]) / 2)
        s = np.concatenate([[0], np.cumsum(step)])
        at = np.interp(np.arange(length), s, turn)  # angle at every row of the strip
        self.x, self.y = (CORE + a * at) * np.cos(at), (CORE + a * at) * np.sin(at)
        half = int(np.ceil(self.r[-1])) + 8
        gy, gx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
        rad, ang = np.hypot(gx, gy), np.arctan2(gy, gx) % (2 * np.pi)
        k = np.rint((rad - CORE - a * ang) / PITCH)  # nearest turn
        t = ang + 2 * np.pi * k
        keep = (t >= 0) & (t <= turn[-1]) & (rad > CORE - 3)
        off = np.abs(rad - CORE - a * t)
        self.half, self.n = half, 2 * half + 1
        self.index = np.flatnonzero(keep)
        self.px, self.py = gx[keep].astype(np.float32), gy[keep].astype(np.float32)
        self.row = np.clip(np.interp(t[keep], turn, s), 0, length - 1.001)
        self.cover = np.clip(EMULSION / 2 + 0.5 - off[keep], 0, 1).astype(np.float32)  # share of the pixel

    def slices(self, strip):
        i = self.row.astype(np.int64)
        w = (self.row - i).astype(np.float32)[:, None]
        return BASE + SILVER * self.cover[:, None] * ((1 - w) * strip[i] + w * strip[i + 1])

    def read(self, values):
        out = np.empty((len(self.x), values.shape[1]), np.float32)
        for j in range(values.shape[1]):
            full = np.zeros(self.n * self.n, np.float32)
            full[self.index] = values[:, j]
            mx, my = ((c + self.half).astype(np.float32).reshape(-1, H + 2 * PAD) for c in (self.x, self.y))
            out[:, j] = cv2.remap(full.reshape(self.n, self.n), mx, my, cv2.INTER_LINEAR).ravel()
        return out


def projector():
    lib = HERE / "ct_projector.so"
    if not lib.exists():
        flags = ["-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC"]
        subprocess.run(["cc", *flags, str(HERE / "ct_projector.c"), "-o", str(lib), "-lm"], check=True)
    lib = ctypes.CDLL(str(lib))
    f = np.ctypeslib.ndpointer(np.float32, flags="C")
    for name in ("project", "backproject"):
        getattr(lib, name).argtypes = [f, f, f, *[ctypes.c_long] * 4, f]
    return lib


def scan(strip, photons, rng):
    """Strip (rows along the film, columns = slices; 1 = black) -> the strip read from the reconstruction."""
    lib, length = projector(), len(strip)
    spiral, out = Spiral(length), np.empty_like(strip)
    det = spiral.n + 2 * int(spiral.n * 0.02) | 1
    freq = np.abs(np.fft.rfftfreq(2 * det))[:, None]  # Ram-Lak
    scale = 4.0 / (spiral.n * BASE)  # line integrals of the plastic alone reach 4 at the centre
    P = len(spiral.px)
    for j in range(0, strip.shape[1], BATCH):
        img = np.ascontiguousarray(spiral.slices(strip[:, j : j + BATCH]), np.float32)
        S = img.shape[1]
        sino = np.empty((ANGLES, det, S), np.float32)
        lib.project(img, spiral.px, spiral.py, P, ANGLES, det, S, sino)
        if photons:
            counts = rng.poisson(photons * np.exp(-scale * sino.astype(np.float64)))
            sino = (-np.log(np.maximum(counts, 1) / photons) / scale).astype(np.float32)
        filtered = np.fft.irfft(np.fft.rfft(sino, 2 * det, axis=1) * freq, axis=1)[:, :det].astype(np.float32)
        back = np.empty_like(img)
        lib.backproject(np.ascontiguousarray(filtered), spiral.px, spiral.py, P, ANGLES, det, S, back)
        out[:, j : j + BATCH] = (spiral.read(back) - BASE) / SILVER
    return out


def film(args):
    """Clean frames, damaged frames (float, 0-255), where the damage is, and the strip of shaken frames."""
    clean, rng = clean_frames(args.video), np.random.default_rng(7)
    scans = [load_scan(p) for p in sorted(Path(args.scans).glob("*.jpg"))]
    hurt, opacity = np.empty(clean.shape, np.float32), np.empty(clean.shape, np.float32)
    for n, c in enumerate(clean):
        opacity[n], light = damage(scans, rng)
        hurt[n] = c + opacity[n] * (np.where(light, 245, 15) - c.astype(np.float32))
    shake = Shake([COUNT], seed=3, centre=(H / 2, W / 2))
    grid = np.mgrid[-PAD : H + PAD, -PAD : W + PAD].astype(np.float64)
    oy, ox = (SOURCE[0] - H) / 2, (SOURCE[1] - W) / 2
    cells = []
    for n in range(COUNT):
        q = shake(n, grid)
        cells.append(
            cv2.remap(
                hurt[n],
                (q[1] + ox).astype(np.float32),
                (q[0] + oy).astype(np.float32),
                cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )
    return clean, opacity, np.clip(np.concatenate(cells), 0, 255)


def make(args):
    out = Path(args.out)
    clean, opacity, strip = film(args)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "truth.npz", clean=clean, opacity=np.rint(opacity * 255).astype(np.uint8))
    seen = scan(np.ascontiguousarray(1 - strip / 255, np.float32), args.photons, np.random.default_rng(11))
    lo, hi = np.percentile(1 - seen, (0.5, 99.5))
    frames = np.rint(np.clip((1 - seen - lo) / (hi - lo), 0, 1) * 65535).astype(np.uint16)
    frames = frames.reshape(COUNT, H + 2 * PAD, W + 2 * PAD)
    save_stack(out / "frames_padded", frames, PAD)
    save_stack(out / "frames", frames[:, PAD:-PAD, PAD:-PAD], 0)


def measure_stabilisation(args):
    """RMS distance of the known maps W_n(B_n(p)) from their mean over the shot, step by step: over the whole
    frame, and only where the background has edges (in the empty sky an error cannot be seen, nor measured).
    """
    out, shake = Path(args.out), Shake([COUNT], seed=3, centre=(H / 2, W / 2))
    z = np.load(out / "stab/transforms.npz")
    stages = {
        "input": Maps(np.repeat(np.eye(3)[None], COUNT, 0), None, (H, W)),
        "chained": Maps(z["chained"], None, (H, W)),
        "path": Maps(z["output_to_input"], None, (H, W)),
        "full": Maps.load(out / "stab/transforms.npz", out / "stab/local_fields.npy", (H, W)),
    }
    for mode in ("tripod", "static"):
        video = np.asarray(load_frames(out / "frames").raw)
        stages[f"vidstab_{mode}"] = VidstabMaps(video, 0, mode)
    cut = np.s_[:, 20 : H - 20 : 10, 20 : W - 20 : 10]
    back = np.median(np.load(out / "truth.npz")["clean"], axis=0).astype(np.float32)  # no bird
    oy, ox = (SOURCE[0] - H) // 2, (SOURCE[1] - W) // 2
    slope = np.hypot(*np.gradient(cv2.GaussianBlur(back, (0, 0), 2)))[oy : oy + H, ox : ox + W][cut[1:]]
    textured = slope > 2  # grey levels per px
    result = {"cuts_after": json.loads((out / "stab/plan.json").read_text())["cuts_after"]}
    for name, maps in stages.items():
        e = np.stack([shake(n, np.asarray(maps.coords(n), np.float64)[cut]) for n in range(COUNT)])
        square = ((e - e.mean(0)) ** 2).sum(1)
        result[name] = {"frame": np.sqrt(square.mean()), "textured": np.sqrt(square[:, textured].mean())}
        print(name, {k: round(v, 2) for k, v in result[name].items()}, flush=True)
    result["textured_share"] = float(textured.mean())
    (out / "stabilisation.json").write_text(json.dumps(result, indent=1))


def export(args):
    """What the network reads (8-bit frames, TV-L1 flows) and the truth in the same coordinates."""
    out, dst = Path(args.out), Path(args.out) / "export"
    shake, truth = Shake([COUNT], seed=3, centre=(H / 2, W / 2)), np.load(out / "truth.npz")
    # without the local field: it is made for bent strips (see public_film.py), and this one is not bent
    maps = Maps(np.load(out / "stab/transforms.npz")["output_to_input"], None, (H, W))
    source = load_frames(out / "frames_padded")
    folders = {k: dst / k for k in ("truth", "damage", "frames/shot_000_119/frames", "flows")}
    for f in folders.values():
        f.mkdir(parents=True, exist_ok=True)
    images = []
    for n in range(COUNT):
        b = np.stack(maps.coords(n))
        images.append(render(source.frame(n), b, (PAD, PAD))[0])
        q = shake(n, b.astype(np.float64))
        mx = (q[1] + (SOURCE[1] - W) / 2).astype(np.float32)
        my = (q[0] + (SOURCE[0] - H) / 2).astype(np.float32)
        for kind, key, how in (("truth", "clean", cv2.INTER_CUBIC), ("damage", "opacity", cv2.INTER_LINEAR)):
            img = cv2.remap(truth[key][n], mx, my, how, borderMode=cv2.BORDER_REPLICATE)
            cv2.imwrite(str(folders[kind] / f"{n:08d}.png"), img)
    lo, hi = np.percentile(np.stack(images[::8]), (1, 99))
    images = [np.clip((x - lo) / (hi - lo), 0, 1) for x in images]
    for n, x in enumerate(images):
        cv2.imwrite(
            str(folders["frames/shot_000_119/frames"] / f"{n:08d}.png"), np.rint(x * 255).astype(np.uint8)
        )
    par = tvl1_params(load_config())
    for n in range(COUNT - 1):
        path = folders["flows"] / f"pair_{n:03d}.npz"
        if not path.exists():
            fw, bw = C.tvl1(images[n], images[n + 1], par), C.tvl1(images[n + 1], images[n], par)
            np.savez_compressed(path, fw=half(fw).astype(np.float16), bw=half(bw).astype(np.float16))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("make", "measure", "export"))
    ap.add_argument("--video")
    ap.add_argument("--scans")
    ap.add_argument(
        "--photons", type=float, default=3e6, help="per ray; the default gives the noise of the CT roll"
    )
    ap.add_argument("--out", default="data/simct")
    args = ap.parse_args()
    {"make": make, "measure": measure_stabilisation, "export": export}[args.step](args)
