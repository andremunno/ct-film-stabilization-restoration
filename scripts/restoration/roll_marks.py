"""How much of the roll's real drawn marks survives restoration: two cases picked by eye.

    python scripts/restoration/roll_marks.py --input $WORK/data/ours_png/mickey \
        --results 90k=$WORK/results/mambaofr_90000_ours ft_raft=... --out roll_marks.json

* stars (frames 45-49, after the hit): drawn stars that persist over several frames. Star A (by
  Mickey's nose) appears in 46, is nearly still 46 -> 47 (3 px) and flies off in 48-49; star B
  (by his head) is the control. Fixed boxes, found on the input; mark = pixels > 70 grey levels
  darker than the median of the box's border.
* action lines (frames 132-138, around Mickey's head): redrawn in every frame at a new place.
  Mark = > 45 levels darker than the median of frames 130-139 in the background around the head;
  the overlap (IoU) with the next frame's mark says how little they persist.

Contrast kept = (surround - mark) in the output / the same in the input (1: kept, 0: erased).
The input frames are those the networks saw (stabilized roll); outputs are run_mambaofr folders.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# (frame, x, y, w, h) on the stabilized roll (1593 x 1175)
STARS = {
    "A": [(46, 814, 603, 52, 58), (47, 817, 603, 48, 54), (48, 763, 529, 59, 68), (49, 717, 458, 71, 68)],
    "B": [(46, 1163, 619, 59, 49), (47, 1162, 617, 60, 55)],
}
LINES = range(132, 139)
LINES_MEDIAN = range(130, 140)
LINES_BOX = (250, 0, 750, 520)  # x, y, w, h: background around the head
PAD = 12


def frame(root, n, sub=""):
    hits = list(Path(root).glob(f"*/{sub}{n:08d}.png"))
    if not hits:
        return None
    return cv2.imread(str(hits[0]), cv2.IMREAD_GRAYSCALE).astype(np.float32)


def stars(inp, outs):
    rows = []
    for name, track in STARS.items():
        for n, x, y, w, h in track:
            a = frame(inp, n, "frames/")[y - PAD : y + h + PAD, x - PAD : x + w + PAD]
            inner = np.zeros(a.shape, bool)
            inner[PAD:-PAD, PAD:-PAD] = True
            bg = np.median(a[~inner])
            mark = (bg - a > 70) & inner
            row = dict(case=f"star {name}", frame=n, px=int(mark.sum()))
            for r, root in outs.items():
                o = frame(root, n)
                if o is not None:
                    o = o[y - PAD : y + h + PAD, x - PAD : x + w + PAD]
                    row[r] = float((np.median(o[~inner]) - o[mark].mean()) / (bg - a[mark].mean()))
            rows.append(row)
    return rows


def lines(inp, outs):
    x, y, w, h = LINES_BOX
    crop = lambda im: im[y : y + h, x : x + w]  # noqa: E731
    blur = lambda im: cv2.GaussianBlur(im, (3, 3), 0)  # noqa: E731
    stack = {n: crop(blur(frame(inp, n, "frames/"))) for n in LINES_MEDIAN}
    med = np.median(np.stack(list(stack.values())), 0)
    masks = {}
    for n in LINES_MEDIAN:
        m = ((med - stack[n]) > 45) & (med > 150)
        masks[n] = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(
            bool
        )
    rows = []
    for n in LINES:
        m, nxt = masks[n], masks[n + 1]
        row = dict(
            case="action lines",
            frame=n,
            px=int(m.sum()),
            iou_next=float((m & nxt).sum() / max((m | nxt).sum(), 1)),
        )
        for r, root in outs.items():
            o = frame(root, n)
            if o is not None:
                row[r] = float((med - crop(o))[m].sum() / (med - stack[n])[m].sum())
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="stabilized roll: shot folders with frames/NNNNNNNN.png")
    ap.add_argument("--results", nargs="+", required=True, help="name=run_mambaofr output folder")
    ap.add_argument("--out")
    args = ap.parse_args()
    outs = dict(r.split("=", 1) for r in args.results)
    rows = stars(args.input, outs) + lines(args.input, outs)
    names = list(outs)
    print(f"{'case':>13} {'frame':>5} {'px':>5} {'IoU next':>8}  " + "  ".join(f"{r:>10}" for r in names))
    for row in rows:
        iou = f"{row['iou_next']:.2f}" if "iou_next" in row else "-"
        vals = "  ".join(f"{row[r]:10.2f}" if r in row else f"{'-':>10}" for r in names)
        print(f"{row['case']:>13} {row['frame']:5d} {row['px']:5d} {iou:>8}  {vals}")
    for case in ("star A", "star B", "action lines"):
        sel = [r for r in rows if r["case"] == case]
        print(
            f"{'mean ' + case:>25}: "
            + "  ".join(
                f"{r} {np.mean([s[r] for s in sel if r in s]):.2f}" for r in names if any(r in s for s in sel)
            )
        )
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
