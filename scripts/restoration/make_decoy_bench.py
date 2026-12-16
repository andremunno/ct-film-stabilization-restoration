"""Synthetic benchmark with ground truth: does a model remove defects and keep decoys?

    python scripts/restoration/make_decoy_bench.py --reds $DATA/REDS/val_sharp \
        --noise $DATA/noise_data_bench --out $DATA/decoy_bench --clips 20 --frames 15 --size 448

Each clip: ``frames`` consecutive clean frames of a validation clip (never used in training), one
random ``size`` crop, upstream degradation (a new defect in every frame) plus one decoy that stays
in view and moves with the scene (src/vunroll/restoration/decoys.py). Use templates no model has
seen, e.g. ``make_noise_data.py --seed 1``: the benchmark then tests the rule, not the templates.

Writes, in the layout of the roll so scripts/restoration/run_mambaofr.py runs on it unchanged:
    frames/clip_CC/frames/NNNNNNNN.png   degraded input (grey), NNNNNNNN = 100*CC + k
    flows/pair_NNN.npz                   TV-L1 of the degraded frames (roll settings)
    truth/clip_CC.npz                    keep (target: clean + decoy), erase (clean, no decoy) and
                                         defect (clean + decoy + defect), all sharpened as upstream's
                                         target, plus defect and decoy masks; metrics in
                                         scripts/restoration/decoy_bench_metrics.py
"""

import argparse
import os
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from vunroll.flow import classical as C
from vunroll.flow.pipeline import load_config, tvl1_params
from vunroll.restoration.decoys import MARK, degrade_clip, make_decoy
from vunroll.restoration.fixed_reds import pair_flows

ARGS = None


def sharpen(grey_u8):
    from VP_code.data.Data_Degradation.util import add_sharpening

    x = np.repeat(grey_u8[..., None], 3, axis=2).astype(np.float32) / 255.0
    return np.rint(np.clip(add_sharpening(x)[..., 0], 0, 1) * 255).astype(np.uint8)


def make_clip(c):
    a = ARGS
    out = Path(a.out)
    if (out / "truth" / f"clip_{c:02d}.npz").exists():
        return c
    par = tvl1_params(load_config(None))
    flow = lambda x, y: C.tvl1(x.astype(np.float32), y.astype(np.float32), par)  # noqa: E731
    clips = sorted(p for p in Path(a.reds).iterdir() if p.is_dir())
    templates = [str(p) for p in sorted(Path(a.noise).rglob("*.png"))]
    for attempt in range(20):
        seed = a.seed * 1_000_003 + 1000 * c + attempt
        random.seed(seed)
        np.random.seed(seed % 2**32)
        clip = clips[c % len(clips)]
        names = sorted(os.listdir(clip))
        start = random.randint(0, len(names) - a.frames)
        imgs = [cv2.imread(str(clip / n)).astype(np.float32) / 255.0 for n in names[start : start + a.frames]]
        h, w = imgs[0].shape[:2]
        top, left = random.randint(0, h - a.size), random.randint(0, w - a.size)
        crops = [im[top : top + a.size, left : left + a.size] for im in imgs]
        decoy = make_decoy(crops, templates, seed, flow)
        if decoy is not None:
            break
    else:
        raise RuntimeError(f"clip {c}: no decoy stays in view")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    lq, _, ex = degrade_clip(crops, texture_url=a.noise, decoy=decoy, templates=templates, extras=True)
    lq = np.stack([np.rint(np.clip(x[..., 0], 0, 1) * 255) for x in lq]).astype(np.uint8)
    clean, with_decoy, with_defect = (np.stack(ex[k]) for k in ("clean", "with_decoy", "with_defect"))
    defect = np.abs(with_defect.astype(np.int16) - with_decoy) > MARK
    decoy_mask = (np.abs(with_decoy.astype(np.int16) - clean) > MARK) & ~defect

    fdir = out / "frames" / f"clip_{c:02d}" / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    (out / "flows").mkdir(parents=True, exist_ok=True)
    for k in range(a.frames):
        n = 100 * c + k
        cv2.imwrite(str(fdir / f"{n:08d}.png"), lq[k])
        if k + 1 < a.frames:
            fw, bw = pair_flows(lq[k], lq[k + 1], par)
            np.savez_compressed(out / "flows" / f"pair_{n:03d}.npz", fw=fw, bw=bw)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "truth" / f"clip_{c:02d}.npz",
        keep=np.stack([sharpen(x) for x in with_decoy]),
        erase=np.stack([sharpen(x) for x in clean]),
        defect=np.stack([sharpen(x) for x in with_defect]),
        defect_mask=defect,
        decoy_mask=decoy_mask,
        clip=clip.name,
        start=start,
        crop=np.array([top, left]),
        decoy=decoy["template"],
    )
    return c


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reds", required=True, help="clean validation clips (one folder of frames per clip)")
    ap.add_argument("--noise", required=True, help="templates (unseen in training)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", type=int, default=20)
    ap.add_argument("--frames", type=int, default=15)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    )
    ARGS = ap.parse_args()
    assert ARGS.frames <= 100, "frame numbers are 100*clip + k"
    cv2.setNumThreads(1)
    with Pool(ARGS.workers) as pool:
        for c in pool.imap_unordered(make_clip, range(ARGS.clips)):
            print("clip", c, flush=True)


if __name__ == "__main__":
    main()
