"""Render original/locked/local comparison from existing exported frame stacks."""

import argparse
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from vunroll.io.frames import load_frames


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refined", default="results/stabilized_ncc_nonrigid_full")
    ap.add_argument("--baseline", help="Previous non-rigid output to compare against recovery")
    ap.add_argument("--baseline-label", help="Override the middle panel label")
    ap.add_argument("--refined-label", help="Override the right panel label")
    args = ap.parse_args()
    a = load_frames("data/frames/gtfree_borderlock")
    b = load_frames(args.baseline or "results/stabilized_ncc_locked")
    bstart = b.meta.get("stabilization", {}).get("source_frames", [0])[0] if args.baseline else 0
    c = load_frames(args.refined)
    start, stop = c.meta["stabilization"]["source_frames"]
    if len(c) != stop - start:
        raise ValueError("Refined metadata does not match its frame count")
    if not 0 <= start < stop <= len(a) or not bstart <= start < stop <= bstart + len(b):
        raise ValueError("Original and baseline must cover the refined source range")
    baseline_label = args.baseline_label or ("Previous non-rigid" if args.baseline else "Locked affine")
    refined_label = args.refined_label or (
        "Non-rigid + pair recovery" if args.baseline else "Affine + non-rigid NCC"
    )
    out = Path(args.refined) / "comparison_all_frames_16fps.mp4"
    with imageio.get_writer(str(out), fps=16, codec="libx264", quality=9, macro_block_size=None) as writer:
        for i, n in enumerate(range(start, stop)):
            panels = []
            for stack, k, label in [
                (a, n, "Original CT"),
                (b, n - bstart, baseline_label),
                (c, i, refined_label),
            ]:
                gray = cv2.resize(
                    np.clip(stack.frame(k) * 255, 0, 255).astype(np.uint8),
                    (640, 472),
                    interpolation=cv2.INTER_AREA,
                )
                panel = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                panel = cv2.copyMakeBorder(panel, 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=(22, 22, 22))
                cv2.putText(
                    panel,
                    f"{label} | source frame {n}",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
                panels.append(panel)
            frame = np.concatenate(panels, axis=1)
            writer.append_data(frame)
            if i == min(150, len(c) - 1):
                imageio.imwrite(str(out.with_suffix(".png")), frame)
    reader = imageio.get_reader(str(out))
    assert reader.count_frames() == len(c)
    print(reader.get_meta_data())
    reader.close()
    print(out.resolve())


if __name__ == "__main__":
    main()
