"""Side-by-side MP4 of the original frames and any number of stabilization stages.

    python scripts/compare_video.py --out comparison.mp4 \
        --stage "flowlock" results/flow_stabilization_restitch/transforms.npz \
            results/flow_stabilization_restitch/local_fields.npy \
        --source data/frames/restitch_borderlock_padded

Stages are rendered from --source (padded frames remove the old black borders;
omit it to see a stage exactly as rendered from the standard export).
The panels of a frame share the original frame's intensity window.
"""

import argparse
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from vunroll.io.frames import load_frames
from vunroll.stabilization.flowlock import Maps, render


def panel(image, lo, hi, title, scale):
    gray = (np.clip((image - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.rectangle(gray, (0, 0), (gray.shape[1], 22), 0, -1)
    cv2.putText(gray, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA)
    return gray


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--stage", nargs=3, action="append", default=[], metavar=("TITLE", "TRANSFORMS", "FIELDS")
    )
    ap.add_argument("--frames", default="data/frames/restitch_borderlock")
    ap.add_argument("--source", help="(padded) frames to render the stages from; default --frames")
    ap.add_argument("--original-title", default="Original")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--scale", type=float, default=0.4)
    args = ap.parse_args()

    frames = load_frames(args.frames)
    source = load_frames(args.source or args.frames)
    pad = (source.meta.get("pad", {}).get("y", 0), source.meta.get("pad", {}).get("x", 0))
    stages = [(title, Maps.load(t, f, frames.shape[1:])) for title, t, f in args.stage]
    encoder = None
    for n in range(len(frames)):
        raw = frames.frame(n)
        lo, hi = np.percentile(raw, [1, 99])
        tiles = [panel(raw, lo, hi, args.original_title, args.scale)]
        tiles += [
            panel(render(source.frame(n), maps.coords(n), pad)[0], lo, hi, title, args.scale)
            for title, maps in stages
        ]
        row = np.concatenate(tiles, axis=1)
        row = row[: row.shape[0] // 2 * 2, : row.shape[1] // 2 * 2]
        cv2.putText(
            row, f"frame {n}", (row.shape[1] - 110, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA
        )
        if encoder is None:
            encoder = subprocess.Popen(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "gray",
                    "-s",
                    f"{row.shape[1]}x{row.shape[0]}",
                    "-r",
                    str(args.fps),
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    args.out,
                ],
                stdin=subprocess.PIPE,
            )
        encoder.stdin.write(row.tobytes())
    encoder.stdin.close()
    encoder.wait()
    print(f"{len(frames)} frames -> {args.out}")


if __name__ == "__main__":
    main()
