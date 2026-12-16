"""Figure of the restoration of the simulated roll next to its clean version: a frame, and two details.

    python experiments/restored_figure.py --export data/simct/export --raft DIR --tvl1 DIR --out data/simulated_restored.png

DIR: frames restored by one network with RAFT and with TV-L1. Film: Big Buck Bunny (c) Blender Foundation, CC BY 3.0.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

ROWS = {  # label: (frame, top, left, height, width)
    "Frame 52": (52, 0, 130, 500, 750),
    "Still parts": (52, 330, 330, 160, 240),
    "Moving head": (52, 40, 430, 160, 240),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True)
    ap.add_argument("--raft", required=True)
    ap.add_argument("--tvl1", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    export = Path(args.export)
    columns = {
        "CT input": export / "frames/shot_000_119/frames",
        "With RAFT": Path(args.raft),
        "With TV-L1": Path(args.tvl1),
        "Clean film": export / "truth",
    }
    fig, axes = plt.subplots(len(ROWS), len(columns), figsize=(6.9, 3.65), dpi=220)
    for line, (label, (n, y, x, h, w)) in zip(axes, ROWS.items()):
        for ax, folder in zip(line, columns.values()):
            image = cv2.imread(str(folder / f"{n:08d}.png"), cv2.IMREAD_GRAYSCALE)
            ax.imshow(image[y : y + h, x : x + w], cmap="gray", vmin=0, vmax=255, interpolation="antialiased")
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
        line[0].set_ylabel(label, fontsize=11)
    for ax, title in zip(axes[0], columns):
        ax.set_title(title, fontsize=11, pad=3)
    fig.subplots_adjust(0.04, 0.01, 0.995, 0.935, 0.02, 0.03)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
