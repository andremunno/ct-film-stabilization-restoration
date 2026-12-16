"""Figure of the two films that can be shown: one frame, and the mean of the shot before and after stabilization.

In the mean of a shot what stands still is sharp. flowlock without the local field (step 3), as these strips are not
bent; vid.stab in the better of its two modes. Bottom row: Big Buck Bunny (c) Blender Foundation, CC BY 3.0.

    python experiments/public_figure.py --data data --out data/public_films.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from public_film import VidstabMaps

from vunroll.io.frames import load_frames
from vunroll.stabilization.flowlock import Maps, render


def row(folder, padded, stab, start, stop, shown, mode):
    stack, source = np.asarray(load_frames(folder).raw[start:stop]), load_frames(padded)
    maps = Maps(np.load(stab / "transforms.npz")["output_to_input"], None, stack.shape[1:])
    pad = source.meta["pad"]["y"], source.meta["pad"]["x"]
    vidstab = VidstabMaps(stack, start, mode).video.astype(np.float32)
    flowlock = sum(render(source.frame(n), maps.coords(n), pad)[0] for n in range(start, stop))
    return [
        stack[shown].astype(np.float32),
        stack.mean(0),
        vidstab.sum(0) / np.maximum((vidstab > 0).sum(0), 1),
        flowlock,
    ]


def stretch(x):
    lo, hi = np.percentile(x, (0.5, 99.5))
    return np.clip((x - lo) / (hi - lo), 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    film, ct = Path(args.data) / "public_film", Path(args.data) / "simct"
    sign, trucks = json.loads((film / "lengths.json").read_text())
    rows = {
        "Trucks\n(as it is)": row(
            film / "native", film / "native_padded", film / "stab_native", sign, sign + trucks, 70, "tripod"
        ),
        "Simulated\nroll": row(ct / "frames", ct / "frames_padded", ct / "stab", 0, 120, 52, "static"),
    }
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 2.35), dpi=200)
    for line, (label, images) in zip(axes, rows.items()):
        for ax, image in zip(line, images):
            rows_shown = image.shape[1] * 9 // 16  # the trucks are taller: without sky and ground
            top = min(20, image.shape[0] - rows_shown)
            ax.imshow(
                stretch(image[top : top + rows_shown]),
                cmap="gray",
                vmin=0,
                vmax=1,
                interpolation="antialiased",
            )
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
        line[0].set_ylabel(label, fontsize=11)
    for ax, title in zip(axes[0], ("One frame", "Mean, input", "Mean, vid.stab", "Mean, flowlock")):
        ax.set_title(title, fontsize=11, pad=3)
    fig.subplots_adjust(0.085, 0.01, 0.995, 0.91, 0.03, 0.05)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
