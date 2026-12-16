"""Fixed degraded REDS samples with their TV-L1 flows, for the MambaOFR flow fine-tuning.

    # training samples (shard with --start/--stop to run several jobs; existing files are skipped)
    python scripts/restoration/make_fixed_reds.py train --reds $DATA/REDS/train_sharp \
        --noise $DATA/noise_data --out $DATA/fixed_reds --count 16000 --workers 32
    # TV-L1 for the validation clips, on the frames as the trainer resizes them
    python scripts/restoration/make_fixed_reds.py val --lq $DATA/REDS_val_degraded/lq \
        --out $DATA/fixed_reds_val_flows --workers 32

Each training sample follows upstream ``Film_dataset_1`` (with our fix: the sampled frames are
read, not the first ones of the clip): a random clip, a temporal interval from {1, 2}, ``num_frame``
consecutive frames at that interval, one random ``size`` x ``size`` crop shared by the frames, then
upstream ``degradation_video_list_4`` with our scratch templates. The TV-L1 flows are computed on
the degraded frames, as on the roll at test time. Needs MambaOFR (VP_code) on PYTHONPATH.
Sample i is reproducible from (seed, i). Format: see src/vunroll/restoration/fixed_reds.py.
With --decoys p, a fraction p of the samples also gets a decoy (src/vunroll/restoration/decoys.py):
the same sample, same defects and degradation, plus one persistent mark in input and target.
"""

import argparse
import os
import random
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from vunroll.flow import classical as C
from vunroll.flow.pipeline import load_config, tvl1_params
from vunroll.restoration.decoys import degrade_clip, make_decoy
from vunroll.restoration.fixed_reds import clip_flows, pair_flows

ARGS = None


def make_sample(i):
    a = ARGS
    path = Path(a.out) / f"sample_{i:06d}.npz"
    if path.exists():
        return i, 0.0
    t0 = time.time()
    from VP_code.data.Data_Degradation.util import degradation_video_list_4

    seed = a.seed * 1_000_003 + i
    random.seed(seed)
    np.random.seed(seed % 2**32)
    clips = sorted(p for p in Path(a.reds).iterdir() if p.is_dir())
    clip = random.choice(clips)
    names = sorted(os.listdir(clip))
    interval = random.choice(a.intervals)
    span = (a.num_frame - 1) * interval
    start = random.randint(0, len(names) - 1 - span)
    frames = list(range(start, start + span + 1, interval))
    imgs = [cv2.imread(str(clip / names[k])).astype(np.float32) / 255.0 for k in frames]
    h, w = imgs[0].shape[:2]
    top, left = random.randint(0, h - a.size), random.randint(0, w - a.size)
    crops = [im[top : top + a.size, left : left + a.size] for im in imgs]
    decoy = None
    if a.decoys > 0 and random.Random(seed * 7919 + 1).random() < a.decoys:
        # drawn with its own seed and blended without random numbers: the defects and degradation
        # below are the same as for this sample without a decoy (vunroll.restoration.decoys)
        par = tvl1_params(load_config(None))
        templates = [str(p) for p in sorted(Path(a.noise).rglob("*.png"))]
        decoy = make_decoy(
            crops,
            templates,
            seed * 7919 + 2,
            lambda x, y: C.tvl1(x.astype(np.float32), y.astype(np.float32), par),
        )
    if a.decoys > 0:
        lq, gt = degrade_clip(crops, texture_url=a.noise, decoy=decoy)
    else:
        lq, gt = degradation_video_list_4(crops, texture_url=a.noise)
    # upstream degrades in grey and repeats it to 3 channels: keep one
    lq = np.stack([np.rint(np.clip(x[..., 0], 0, 1) * 255) for x in lq]).astype(np.uint8)
    gt = np.stack([np.rint(np.clip(x[..., 0], 0, 1) * 255) for x in gt]).astype(np.uint8)
    fw, bw = clip_flows(lq, tvl1_params(load_config(None)))
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        lq=lq,
        gt=gt,
        fw=fw,
        bw=bw,
        clip=clip.name,
        frames=np.array(frames),
        crop=np.array([top, left]),
        decoy=str(decoy["template"]) if decoy else "",
    )
    os.replace(tmp, path)
    return i, time.time() - t0


def resize_368_short_side(img):
    """VP_code.data.dataset.resize_368_short_side (copied: that module imports torch): BGR float -> grey."""
    from PIL import Image
    from VP_code.data.Data_Degradation.util import transfer_1, transfer_2

    frame = transfer_1(img)
    w, h = frame.size
    size = (368, int(368 * h / w) // 16 * 16) if w < h else (int(368 * w / h) // 16 * 16, 368)
    return transfer_2(frame.resize(size, resample=Image.BILINEAR).convert("RGB"))


def make_val_pair(job):
    clip, k = job
    a = ARGS
    out = Path(a.out) / clip / f"pair_{k:03d}.npz"
    if out.exists():
        return job, 0.0
    t0 = time.time()
    names = sorted(os.listdir(Path(a.lq) / clip))
    grey = []
    for n in names[k : k + 2]:  # as the trainer reads it: BGR, resized, grey repeated to 3 channels
        img = resize_368_short_side(cv2.imread(str(Path(a.lq) / clip / n)).astype(np.float32) / 255.0)
        grey.append(np.rint(np.clip(img[..., 0], 0, 1) * 255).astype(np.uint8))
    fw, bw = pair_flows(grey[0], grey[1], tvl1_params(load_config(None)))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, fw=fw, bw=bw)
    os.replace(tmp, out)
    return job, time.time() - t0


def run(fn, jobs, workers):
    done, t0 = 0, time.time()
    with Pool(workers) as pool:
        for _, dt in pool.imap_unordered(fn, jobs, chunksize=4):
            done += 1
            if done % 200 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("train", "val"))
    ap.add_argument("--reds", help="REDS train_sharp (000/, 001/, ...)")
    ap.add_argument("--noise", help="scratch templates (noise_data)")
    ap.add_argument("--lq", help="degraded validation clips (one folder per clip)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=16000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--num-frame", type=int, default=7)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--intervals", type=int, nargs="+", default=[1, 2])
    ap.add_argument(
        "--decoys",
        type=float,
        default=0.0,
        help="fraction of samples with a decoy: a persistent mark that moves with the scene and is kept "
        "in the target (0: upstream samples)",
    )
    ap.add_argument(
        "--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    )
    ARGS = ap.parse_args()
    Path(ARGS.out).mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if ARGS.step == "train":
        assert ARGS.reds and ARGS.noise, "train needs --reds and --noise"
        jobs = list(range(ARGS.start, min(ARGS.stop or ARGS.count, ARGS.count)))
        run(make_sample, jobs, ARGS.workers)
    else:
        assert ARGS.lq, "val needs --lq"
        clips = sorted(p.name for p in Path(ARGS.lq).iterdir() if p.is_dir())
        jobs = [(c, k) for c in clips for k in range(len(os.listdir(Path(ARGS.lq) / c)) - 1)]
        run(make_val_pair, jobs, ARGS.workers)


if __name__ == "__main__":
    main()
