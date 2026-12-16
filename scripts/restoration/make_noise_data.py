"""Synthetic scratch/dust templates for MambaOFR's degradation model (replaces the RTN `noise_data`).

The RTN templates (https://github.com/raywzy/Bringing-Old-Films-Back-to-Life, "relabled scratch
templates") are no longer downloadable. MambaOFR's degradation code
(VP_code/data/Data_Degradation/util.py, texture_augmentation.py) expects:

    noise_data/001 ... 012/*.png   grayscale, light background, defects DARKER than the background

and treats the folders differently:
    001        moving-line clips: one template per clip, shifted sideways frame by frame, never rotated
    008        always resized whole to the crop (no crop, no rotation): keeps orientation
    011        always blended with "addition" (dark template features become BRIGHT defects)
    002-007, 009, 012   dilated by a random 1 or 3 px min-filter
    others     cropped around a defect (box 150-360 px), rotated 0-360 deg, contrast x2-4 (70%)
Blending: addition -> bright defects, subtract/multiply -> dark defects (random per frame, except 011).

The defect types follow what the restitched Mickey roll shows (frames minus a temporal median of
their neighbours, results/flow_stabilization_restitch/defects/):
  * thin (1-2 px) vertical segments, 30-300 px long, bright or dark, different in every frame
  * sparse dark specks (2-6 px) and small dirt blobs, sometimes in vertical chains
  * a faint fine vertical striation over the whole frame, with wider soft vertical bands
  * fine horizontal ripples and bands, uneven illumination
  * grain ~6.5/255 (already covered by MambaOFR's noise, 5-10/255), slightly correlated vertically
Orientation-dependent ones (vertical/horizontal) go to 008 and 001, the only folders not rotated;
generic film dirt (specks, blobs, hairs, scratches, stains) goes to the rotated folders.
Sizes: training crops are 256 px; 008 is generated at 512 px (halved when resized), the others at
1024 px (a 150-360 px box is resized to 256).

    python scripts/restoration/make_noise_data.py --out /scratch/$USER/mambaofr-data/noise_data
    python scripts/restoration/make_noise_data.py --out /tmp/nd --preview /tmp/nd_preview.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

BG = 252.0  # background level (white); defects are darker


def _canvas(rng, size):
    """Light background with faint grain, as a scanned template has."""
    return BG + rng.normal(0, 1.2, (size, size))


def _finish(img):
    return np.clip(img, 0, 255).astype(np.uint8)


def _stamp_line(img, x0, y0, x1, y1, depth, width):
    """Darken along a segment, antialiased, by `depth` grey levels."""
    layer = np.zeros_like(img, dtype=np.float32)
    cv2.line(layer, (int(x0), int(y0)), (int(x1), int(y1)), 1.0, max(1, int(round(width))), cv2.LINE_AA)
    img -= depth * layer


def _vertical_segment(rng, img, x, y0, length, width, depth):
    """Vertical segment with intensity varying along it and occasional gaps, like the roll's lines."""
    h = img.shape[0]
    y1 = min(h - 1, y0 + length)
    ys = np.arange(y0, y1)
    if len(ys) < 2:
        return
    prof = depth * (
        0.6 + 0.4 * np.abs(np.sin(np.linspace(0, rng.uniform(1, 6) * np.pi, len(ys)) + rng.uniform(0, 6)))
    )
    if rng.random() < 0.4:  # gaps
        for _ in range(rng.integers(1, 4)):
            g0 = rng.integers(0, len(ys))
            prof[g0 : g0 + rng.integers(3, 25)] = 0
    drift = np.cumsum(rng.normal(0, 0.05, len(ys)))  # a scratch is almost, not exactly, straight
    xs = x + drift
    for w in range(int(np.ceil(width))):
        xi = np.clip(np.round(xs + w).astype(int), 0, img.shape[1] - 1)
        frac = 1.0 if w < int(width) else (width - int(width))
        img[ys, xi] -= prof * frac


def _blob(rng, img, cx, cy, r, depth, rough=0.35):
    """Irregular dark blob (dirt): a polygon with noisy radius, softened."""
    n = rng.integers(8, 16)
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = r * (1 + rough * rng.normal(0, 1, n))
    pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)
    layer = np.zeros_like(img, dtype=np.float32)
    cv2.fillPoly(layer, [pts], 1.0, cv2.LINE_AA)
    if r > 3:
        layer = cv2.GaussianBlur(layer, (0, 0), max(0.6, r * 0.12))
    img -= depth * layer


def _curve(rng, img, depth, width, length):
    """Hair / fibre: a smooth random walk."""
    h, w = img.shape
    x, y = rng.uniform(80, w - 80), rng.uniform(80, h - 80)
    a = rng.uniform(0, 2 * np.pi)
    da = 0.0
    pts = [(x, y)]
    for _ in range(int(length / 3)):
        da = 0.9 * da + rng.normal(0, 0.06)
        a += da
        x, y = x + 3 * np.cos(a), y + 3 * np.sin(a)
        pts.append((x, y))
    layer = np.zeros_like(img, dtype=np.float32)
    cv2.polylines(layer, [np.array(pts, np.int32)], False, 1.0, max(1, int(width)), cv2.LINE_AA)
    img -= depth * layer


# ---------------------------------------------------------------- folder generators (1024 px unless noted)


def moving_lines(rng, size=1024):
    """001: 1-3 full-height vertical lines (MambaOFR shifts them sideways between frames)."""
    img = _canvas(rng, size)
    for _ in range(rng.integers(1, 4)):
        _vertical_segment(
            rng, img, rng.uniform(60, size - 60), 0, size, rng.uniform(1, 3), rng.uniform(70, 170)
        )
    return img


def hairs(rng, size=1024):
    """002: fibres and hairs."""
    img = _canvas(rng, size)
    for _ in range(rng.integers(1, 5)):
        _curve(rng, img, rng.uniform(80, 200), rng.choice([1, 1, 2]), rng.uniform(60, 400))
    return img


def short_scratches(rng, size=1024):
    """003: short straight scratches, the roll's 30-300 px segments (rotated by the loader)."""
    img = _canvas(rng, size)
    for _ in range(rng.integers(2, 10)):
        x, y = rng.uniform(60, size - 60), rng.uniform(0, size - 60)
        _vertical_segment(
            rng, img, x, int(y), int(rng.uniform(30, 300)), rng.uniform(1, 2.5), rng.uniform(60, 180)
        )
    return img


def specks(rng, size=1024):
    """004: sparse dark specks, 1-4 px (dilated by the loader to ~2-6 px)."""
    img = _canvas(rng, size)
    for _ in range(rng.integers(15, 120)):
        _blob(
            rng,
            img,
            rng.uniform(40, size - 40),
            rng.uniform(0, size),
            rng.uniform(0.8, 3),
            rng.uniform(80, 200),
            0.2,
        )
    return img


def dirt(rng, size=1024):
    """005: dirt blobs 4-20 px, sometimes in vertical chains as on the roll."""
    img = _canvas(rng, size)
    for _ in range(rng.integers(3, 15)):
        cx, cy = rng.uniform(60, size - 60), rng.uniform(60, size - 60)
        if rng.random() < 0.35:  # chain
            for k in range(rng.integers(3, 9)):
                _blob(
                    rng,
                    img,
                    cx + rng.normal(0, 2),
                    cy + k * rng.uniform(12, 30),
                    rng.uniform(2, 7),
                    rng.uniform(90, 200),
                )
        else:
            _blob(rng, img, cx, cy, rng.uniform(3, 18), rng.uniform(70, 200))
    return img


def mottle(rng, size=1024):
    """006: mottled, blotchy background (the residual's medium-scale texture), with a few specks."""
    img = _canvas(rng, size)
    n = rng.normal(0, 1, (size, size)).astype(np.float32)
    f = cv2.GaussianBlur(n, (0, 0), rng.uniform(3, 10))
    f = f / (f.std() + 1e-6)
    img -= np.clip(f - rng.uniform(1.2, 2.0), 0, None) * rng.uniform(12, 30)
    for _ in range(rng.integers(0, 20)):
        _blob(
            rng,
            img,
            rng.uniform(40, size - 40),
            rng.uniform(0, size),
            rng.uniform(1, 3),
            rng.uniform(80, 180),
            0.2,
        )
    return img


def cracks(rng, size=1024):
    """007: branching cracks."""
    img = _canvas(rng, size)

    def branch(x, y, a, length, depth, level):
        steps = int(length / 4)
        pts = [(x, y)]
        for _ in range(steps):
            a += rng.normal(0, 0.25)
            x, y = x + 4 * np.cos(a), y + 4 * np.sin(a)
            pts.append((x, y))
            if level < 3 and rng.random() < 0.04:
                branch(
                    x,
                    y,
                    a + rng.choice([-1, 1]) * rng.uniform(0.4, 1.2),
                    length * 0.5,
                    depth * 0.8,
                    level + 1,
                )
        layer = np.zeros_like(img, dtype=np.float32)
        cv2.polylines(layer, [np.array(pts, np.int32)], False, 1.0, 1, cv2.LINE_AA)
        img[:] -= depth * layer

    for _ in range(rng.integers(1, 4)):
        branch(
            rng.uniform(150, size - 150),
            rng.uniform(150, size - 150),
            rng.uniform(0, 2 * np.pi),
            rng.uniform(150, 500),
            rng.uniform(90, 180),
            0,
        )
    return img


def ct_field(rng, size=512):
    """008 (whole frame, not rotated, 512 px -> 256 crop): the roll's scan artefacts.

    Mix of: sparse thin vertical segments (impulsive, per frame), a faint fine vertical striation
    with soft wide vertical bands, fine horizontal ripples, horizontal bands, uneven illumination.
    """
    img = _canvas(rng, size)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    kinds = rng.random(5) < np.array([0.75, 0.55, 0.3, 0.3, 0.3])
    if not kinds.any():
        kinds[0] = True
    if kinds[0]:  # thin vertical segments, 2-4 px here -> 1-2 px in the crop
        for _ in range(rng.integers(1, 7)):
            _vertical_segment(
                rng,
                img,
                rng.uniform(4, size - 8),
                int(rng.uniform(0, size - 40)),
                int(rng.uniform(40, 500)),
                rng.uniform(1.5, 4),
                rng.uniform(50, 160),
            )
    if kinds[1]:  # fine vertical striation + soft vertical bands
        cols = rng.normal(0, 1, size).astype(np.float32)
        fine = np.abs(cols) * rng.uniform(4, 12)
        soft = cv2.GaussianBlur(
            rng.normal(0, 1, (1, size)).astype(np.float32), (0, 0), rng.uniform(6, 30)
        ).ravel()
        soft = np.clip(soft / (soft.std() + 1e-6), 0, None) * rng.uniform(5, 20)
        along = 0.7 + 0.3 * cv2.GaussianBlur(
            rng.random((size, 1)).astype(np.float32), (0, 0), 40
        )  # varies down the frame
        img -= (fine + soft)[None, :] * along
    if kinds[2]:  # fine horizontal ripples (dark frames of the roll)
        period = rng.uniform(3, 9)
        wav = np.sin(2 * np.pi * (yy + 6 * np.sin(2 * np.pi * xx / rng.uniform(150, 600))) / period)
        img -= np.clip(wav, 0, None) * rng.uniform(6, 18) * (rng.random((size, 1)) < 0.6)
    if kinds[3]:  # horizontal bands
        for _ in range(rng.integers(1, 4)):
            c, w = rng.uniform(0, size), rng.uniform(5, 60)
            img -= rng.uniform(10, 35) * np.exp(-0.5 * ((yy - c) / w) ** 2)
    if kinds[4]:  # uneven illumination (smooth, low frequency)
        g = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), size / 6)
        img -= np.clip(g / (g.std() + 1e-6), 0, None) * rng.uniform(8, 25)
    return img


def long_scratches(rng, size=1024):
    """009: clusters of parallel strokes (rubbing marks)."""
    img = _canvas(rng, size)
    for _ in range(rng.integers(1, 3)):
        x, y, a = rng.uniform(150, size - 150), rng.uniform(150, size - 150), rng.uniform(0, np.pi)
        for k in range(rng.integers(3, 10)):
            off = k * rng.uniform(3, 9)
            L = rng.uniform(60, 260)
            x0, y0 = x + off * np.sin(a), y - off * np.cos(a)
            _stamp_line(
                img,
                x0,
                y0,
                x0 + L * np.cos(a),
                y0 + L * np.sin(a),
                rng.uniform(60, 150),
                rng.choice([1, 1, 2]),
            )
    return img


def stains(rng, size=1024):
    """010: large soft stains with a darker rim (water marks)."""
    img = _canvas(rng, size)
    for _ in range(rng.integers(1, 4)):
        cx, cy, r = rng.uniform(200, size - 200), rng.uniform(200, size - 200), rng.uniform(40, 160)
        layer = np.zeros_like(img, dtype=np.float32)
        _blob(rng, layer, cx, cy, r, -1.0, 0.25)  # layer now has +1 inside
        inner = cv2.GaussianBlur(layer, (0, 0), r * 0.15)
        rim = np.clip(layer - cv2.erode(layer, np.ones((7, 7), np.uint8)), 0, 1)
        rim = cv2.GaussianBlur(rim, (0, 0), 1.2)
        img -= inner * rng.uniform(20, 60) + rim * rng.uniform(40, 120)
    return img


def bright_dust(rng, size=1024):
    """011 (always 'addition' -> BRIGHT): the roll's bright specks and short bright segments."""
    img = _canvas(rng, size)
    for _ in range(rng.integers(10, 80)):
        _blob(
            rng,
            img,
            rng.uniform(40, size - 40),
            rng.uniform(0, size),
            rng.uniform(0.8, 4),
            rng.uniform(100, 220),
            0.25,
        )
    for _ in range(rng.integers(0, 4)):
        _vertical_segment(
            rng,
            img,
            rng.uniform(60, size - 60),
            int(rng.uniform(0, size - 60)),
            int(rng.uniform(30, 250)),
            rng.uniform(1, 2),
            rng.uniform(100, 200),
        )
    return img


def film_scratches(rng, size=1024):
    """012: long, slightly curved scratches across the template."""
    img = _canvas(rng, size)
    for _ in range(rng.integers(1, 4)):
        x = rng.uniform(80, size - 80)
        bend = rng.uniform(-40, 40)
        ys = np.arange(0, size, 4)
        xs = x + bend * np.sin(np.pi * ys / size) + np.cumsum(rng.normal(0, 0.15, len(ys)))
        pts = np.stack([xs, ys], 1).astype(np.int32)
        layer = np.zeros_like(img, dtype=np.float32)
        cv2.polylines(layer, [pts], False, 1.0, int(rng.choice([1, 1, 2])), cv2.LINE_AA)
        img -= layer * rng.uniform(70, 170)
    return img


# folder -> (generator, count). 008 is the most frequent on purpose: it carries the roll's scan
# artefacts; templates are drawn uniformly over all files, so counts set the mix.
FOLDERS = {
    "001": (moving_lines, 60),
    "002": (hairs, 70),
    "003": (short_scratches, 100),
    "004": (specks, 120),
    "005": (dirt, 100),
    "006": (mottle, 60),
    "007": (cracks, 50),
    "008": (ct_field, 260),
    "009": (long_scratches, 50),
    "010": (stains, 50),
    "011": (bright_dust, 100),
    "012": (film_scratches, 60),
}


def check(img, folder):
    """The loader samples an anchor among pixels darker than mean-15 (mean-25 for 001) outside a
    40 px border; a template with no such pixel is just resized whole. Make sure there are some."""
    m = img < img.mean() - (25 if folder == "001" else 15)
    m[:, :40] = m[:, -40:] = False
    return folder == "008" or m.sum() > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--scale", type=float, default=1.0, help="multiply the counts (e.g. 0.1 for a quick look)"
    )
    ap.add_argument("--preview", help="also write a contact sheet with 2 templates per folder")
    args = ap.parse_args()
    out = Path(args.out)
    sheet = []
    for folder, (gen, count) in FOLDERS.items():
        rng = np.random.default_rng([args.seed, int(folder)])
        (out / folder).mkdir(parents=True, exist_ok=True)
        n = max(1, int(round(count * args.scale)))
        made = 0
        while made < n:
            img = _finish(gen(rng))
            if not check(img, folder):
                continue
            cv2.imwrite(str(out / folder / f"{made:04d}.png"), img)
            if made < 2:
                tile = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, folder, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
                sheet.append(tile)
            made += 1
        print(folder, gen.__name__, made)
    if args.preview:
        rows = [np.concatenate(sheet[i : i + 6], 1) for i in range(0, len(sheet), 6)]
        cv2.imwrite(args.preview, np.concatenate(rows, 0))


if __name__ == "__main__":
    main()
