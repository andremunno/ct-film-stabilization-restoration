"""Run a trained MambaOFR on our stabilized frames, with RAFT or with our flow.

    python scripts/restoration/run_mambaofr.py --mambaofr ~/MambaOFR \
        --weights ~/MambaOFR/OUTPUT/RNN_Swin_4/models/net_G_120000.pth \
        --frames data/restoration/png/mickey --flow ours --flows data/restoration/flows \
        --out results/restoration/mambaofr_ours

--flow raft keeps MambaOFR's own RAFT (run one frame pair at a time, to fit the GPU); --flow ours replaces it with the precomputed
TV-L1 flows (vunroll.restoration.mambaofr). Everything else is identical, so the two
outputs differ only by the flow. Shots are processed separately, in overlapping
temporal windows; each frame is taken from the window where it is farthest from an edge.
Output: <out>/<shot>/<frame>.png (8 bit, grey) and <out>/<shot>.npy (float16, [0, 1]).
"""

import argparse
import importlib
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from vunroll.restoration.mambaofr import (
    FlowBank,
    chunked_raft,
    pad_to_multiple,
    unpad,
    use_precomputed_flow,
    windows,
)


def load_shot(folder):
    names = sorted(p for p in folder.iterdir() if p.suffix == ".png")
    imgs = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0 for p in names]
    x = torch.from_numpy(np.stack(imgs))[:, None].repeat(1, 3, 1, 1)  # (t, 3, h, w), grey as RGB
    return x * 2 - 1, [int(p.stem) for p in names]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--mambaofr", required=True, help="MambaOFR repository (its RAFT weights path is relative)"
    )
    ap.add_argument("--weights", required=True)
    ap.add_argument("--model", default="RNN_Swin_4")
    ap.add_argument("--frames", required=True, help="folder of shot folders, each with frames/*.png")
    ap.add_argument("--flow", choices=("raft", "ours"), default="raft")
    ap.add_argument("--flows", help="precomputed flows for --flow ours")
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--margin", type=int, default=3)
    ap.add_argument("--shots", default="", help="comma-separated shot folder names (default: all)")
    ap.add_argument("--raft-pairs", type=int, default=1, help="frame pairs per RAFT call (--flow raft)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    frames_root, out = Path(args.frames).resolve(), Path(args.out).resolve()
    weights = Path(args.weights).resolve()
    bank = FlowBank(Path(args.flows).resolve()) if args.flow == "ours" else None
    os.chdir(args.mambaofr)
    sys.path.insert(0, str(Path(args.mambaofr).resolve()))

    net = importlib.import_module(f"VP_code.models.{args.model}").Video_Backbone()
    net.load_state_dict(torch.load(weights, map_location="cpu")["netG"])
    net = net.to(args.device).eval()
    if bank is not None:
        use_precomputed_flow(net)
    else:
        chunked_raft(net, args.raft_pairs)  # all pairs at once does not fit at the roll's resolution

    shots = sorted(p for p in frames_root.iterdir() if p.is_dir())
    if args.shots:
        shots = [p for p in shots if p.name in args.shots.split(",")]
    for shot in shots:
        x, index = load_shot(shot / "frames")
        result = torch.empty(len(index), *x.shape[-2:])
        t0 = time.time()
        for s, e, keep_s, keep_e in windows(len(index), args.window, args.margin):
            clip, pad = pad_to_multiple(x[s:e][None])
            if bank is not None:
                net.precomputed_flow = tuple(
                    pad_to_multiple(f)[0] for f in bank.window(index[s:e], x.shape[-2:])
                )
            with torch.no_grad():
                y = unpad(net(clip.to(args.device)), pad)[0].float().cpu()
            result[keep_s:keep_e] = ((y[keep_s - s : keep_e - s].mean(1) + 1) / 2).clamp(0, 1)
        (out / shot.name).mkdir(parents=True, exist_ok=True)
        for k, img in zip(index, result.numpy()):
            cv2.imwrite(str(out / shot.name / f"{k:08d}.png"), np.rint(img * 255).astype(np.uint8))
        np.save(out / f"{shot.name}.npy", result.numpy().astype(np.float16))
        print(f"{shot.name}: {len(index)} frames, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
