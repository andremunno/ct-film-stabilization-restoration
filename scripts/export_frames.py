"""Cut the film frames out of the unrolled strip as a lossless stack.

The strip is a 2-D image of the whole film: rows run across the film (z), columns along it (arc).
A track file gives the box of every picture on it, in strip pixels. Each box, plus a small margin,
is resampled once (bilinear) onto a common grid at native resolution and stored as uint16. Videos
are no substitute: resizing, 8 bits and H.264 change from frame to frame, which looks like motion.

    python scripts/export_frames.py --strip wholeroll_restitch_healouter_tw3_bandfix_16bit.tif \
        --track border_track.npz --out-dir data/frames/restitch_borderlock

--track: .npz with one value per picture in ``z_lo``, ``z_hi`` (across the film), ``c_lo``, ``c_hi``
(along it), and the scalar ``margin`` (fraction of the picture kept on each side).
--strip: a .npy, or a tiled TIFF, which is read tile by tile.

By default frames are inverted (the film is a negative), turned upright and put in playback order,
which is the reverse of the strip order. ``--pad-y/--pad-x`` extend the grid by that many rows (along
the film) and columns on each side: pixel (y, x) becomes (y + pad_y, x + pad_x), otherwise unchanged;
0 beyond the strip. Stabilization needs this margin, because pictures drift out of their box
(``scripts/stabilize_flow.py fields`` prints how much).

Read the result with ``vunroll.io.frames.load_frames``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap
from scipy.ndimage import map_coordinates


def open_strip(path):
    """Array-like view of the strip that loads only what is indexed."""
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        import tifffile
        import zarr

        return zarr.open(tifffile.imread(path, aszarr=True), mode="r")
    return np.load(path, mmap_mode="r")


def relative_grid(lengths, margin, pad):
    """Sample positions along one axis in units of the picture: 0 and 1 are its two edges.

    The number of samples keeps the median picture at native resolution.
    """
    extent = 1 + 2 * margin
    n = int(round(float(np.median(lengths)) * extent))
    return np.arange(-pad, n + pad) / n * extent - margin


def sample_picture(strip, z, c):
    """Bilinear samples of the strip on the grid z x c (strip pixels); NaN outside the strip."""
    height, width = strip.shape
    first, last = int(np.floor(c[0])) - 1, int(np.ceil(c[-1])) + 2
    left, right = max(first, 0), min(last, width)
    columns = np.asarray(strip[:, left:right], np.float32)
    grid = np.meshgrid(z, c - left, indexing="ij")
    picture = map_coordinates(columns, grid, output=np.float64, order=1, mode="nearest")
    picture[(z < 0) | (z > height - 1)] = np.nan
    picture[:, (c < 0) | (c > width - 1)] = np.nan
    return picture


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strip", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-reverse", action="store_true", help="keep the order of the strip")
    ap.add_argument("--no-invert", action="store_true", help="keep the negative")
    ap.add_argument("--start", type=int, default=0, help="first frame to render, to split the work")
    ap.add_argument("--stop", type=int, default=None, help="one past the last frame to render")
    ap.add_argument("--pad-y", type=int, default=0, help="extra rows (along the film) per side")
    ap.add_argument("--pad-x", type=int, default=0, help="extra columns (across the film) per side")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    strip = open_strip(args.strip)
    track = np.load(args.track)
    z_lo, z_hi, c_lo, c_hi = (track[k].astype(float) for k in ("z_lo", "z_hi", "c_lo", "c_hi"))
    margin = float(track["margin"])
    black, white = np.percentile(np.asarray(strip[::8, ::64], np.float32), [1, 99])

    # Keep the pictures whose box, margin included, lies on the strip (the padding may leave it).
    grid_c = relative_grid(c_hi - c_lo, margin, 0)
    begin, end = c_lo + grid_c[0] * (c_hi - c_lo), c_lo + grid_c[-1] * (c_hi - c_lo)
    boxes = np.flatnonzero((np.floor(begin) >= 2) & (np.ceil(end) + 3 <= strip.shape[1]))
    if not args.no_reverse:
        boxes = boxes[::-1]

    grid_z = relative_grid(z_hi - z_lo, margin, args.pad_x)
    grid_c = relative_grid(c_hi - c_lo, margin, args.pad_y)
    shape = (len(boxes), len(grid_c), len(grid_z))  # upright: the film runs along the rows
    path = out / "frames_uint16.npy"
    if path.exists():
        stack = open_memmap(path, mode="r+")
        if stack.shape != shape or stack.dtype != np.uint16:
            raise SystemExit(f"{path} has shape {stack.shape}, expected {shape}: delete it first")
    else:
        stack = open_memmap(path, mode="w+", dtype=np.uint16, shape=shape)

    stop, t0 = min(args.stop or len(boxes), len(boxes)), time.time()
    for i in range(args.start, stop):
        k = boxes[i]
        z = z_lo[k] + grid_z * (z_hi[k] - z_lo[k])
        c = c_lo[k] + grid_c * (c_hi[k] - c_lo[k])
        picture = np.clip((sample_picture(strip, z, c) - black) / (white - black), 0, 1)
        if not args.no_invert:
            picture = 1 - picture
        stack[i] = np.rint(np.rot90(np.nan_to_num(picture)) * 65535)
        if i % 20 == 0:
            print(f"  frame {i}/{len(boxes)}  ({time.time() - t0:.0f}s)", flush=True)
    stack.flush()

    meta = {
        "description": f"Film frames cut from {Path(args.strip).name}, native resolution, lossless.",
        "stack": path.name,
        "dtype": "uint16",
        "scale": 1 / 65535,
        "shape": list(shape),
        "axes": "frame (playback order), row (along film), col (across film)",
        "reversed_to_playback": not args.no_reverse,
        "inverted_to_positive": not args.no_invert,
        "intensity_window": {"black": float(black), "white": float(white)},
        "margin": margin,
        "pad": {"y": args.pad_y, "x": args.pad_x},
        "source": {"strip": Path(args.strip).name, "track": Path(args.track).name},
        "frames": [
            {
                "index": i,
                "strip_cell": int(k),
                "z": [float(z_lo[k]), float(z_hi[k])],
                "c": [float(c_lo[k]), float(c_hi[k])],
            }
            for i, k in enumerate(boxes)
        ],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"frames {args.start}..{stop - 1} of {len(boxes)} -> {path}", flush=True)


if __name__ == "__main__":
    main()
