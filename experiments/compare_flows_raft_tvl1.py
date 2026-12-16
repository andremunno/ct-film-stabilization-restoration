"""RAFT (MambaOFR's flow network) vs our TV-L1, on the stabilized frames, before any restoration.

MambaOFR uses the flow to fetch, for each pixel, its content in the neighbouring frames. On a
defect (a thin vertical line, a speck) the useful flow is the motion of the picture underneath,
not the defect: a flow that follows the defect brings the defect along. So besides the usual
photometric and forward/backward checks we look at the flow on defect pixels.

Both flows are compared on a half-resolution grid (RAFT's all-pairs correlation at full
resolution needs ~3.4 GB per pair on the CPU):
  * RAFT: raft-sintel, 24 iterations, as in MambaOFR (Video_Backbone.comp_flow), on the 8-bit
    frames MambaOFR receives (prepare_mambaofr.py window), downsampled 2x;
  * TV-L1: our frozen settings (configs/flow_baseline.json) on the full-resolution float frames,
    as prepare_mambaofr.py computes it, then averaged 2x2 and halved.

Per pair (cuts skipped), on the 8-bit half-resolution frames I0, I1 (and I-1), flows fw (0->1), bw (1->0):
  photo   mean |I0 - I1(x + fw)| on in-bounds pixels (20 px border excluded), grey levels
  fb      mean |fw + bw(x + fw)| in px, and the share of pixels above 1 px
  static  pixels where the previous and next frames agree (|I-1 - I1| < 10): the picture does not
          move there, so the right flow is ~0 and C = (I-1 + I1)/2 is the clean value
  defect  static pixels where I0 departs from C by more than 25 grey levels (impulsive defects:
          specks, lines; cartoon outlines are not impulsive and are not counted)
  fetch   mean |I1(x + fw) - C| on defect pixels: what the flow fetches from the next frame for a
          damaged pixel, against the clean value (low = the flow brings back the clean picture);
          the same on the other static pixels as a reference
  flow    mean |fw| on defect pixels and on the other static pixels (should be ~0 on both)
  smooth  mean |grad fw| (px/px)
  time    seconds per direction

    python experiments/compare_flows_raft_tvl1.py --mambaofr /tmp/mof --step 3 \
        --out results/flow_compare_raft_tvl1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from argparse import Namespace  # RAFT checks `'dropout' in args`
from pathlib import Path

import cv2
import numpy as np

from vunroll.flow import classical as C
from vunroll.flow.pipeline import half, load_config, tvl1_params
from vunroll.io.frames import load_frames


def load_raft(mambaofr):
    import torch

    sys.path.insert(0, str(Path(mambaofr).resolve()))
    from VP_code.models.RAFT_core.raft import RAFT

    net = RAFT(Namespace(small=False, mixed_precision=False, alternate_corr=False, dropout=0))
    sd = torch.load(Path(mambaofr) / "pretrained_models/raft-sintel.pth", map_location="cpu")
    net.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
    return net.eval()


def raft_flow(net, a, b):
    """a, b: uint8 HxW. Returns flow a->b, (2, H, W) as (dx, dy) in pixels of a."""
    import torch
    import torch.nn.functional as F

    h, w = a.shape
    ph, pw = (-h) % 8, (-w) % 8
    t = [torch.from_numpy(np.repeat(x[None].astype(np.float32), 3, 0))[None] for x in (a, b)]
    t = [F.pad(x, (0, pw, 0, ph), mode="replicate") for x in t]
    with torch.no_grad():
        _, flow = net(t[0], t[1], iters=24, test_mode=True)
    return flow[0, :, :h, :w].numpy()


def warp(img, flow):
    """img(x + flow(x)); flow (2, H, W) as (dx, dy). Returns warped image and in-bounds mask."""
    h, w = img.shape[-2:]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx + flow[0], gy + flow[1]
    ok = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    if img.ndim == 2:
        return (
            cv2.remap(img.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
            ok,
        )
    return (
        np.stack(
            [
                cv2.remap(c.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                for c in img
            ]
        ),
        ok,
    )


def masks(Ip, I0, I1, border=20):
    """Static pixels (previous and next frames agree) and impulsive defects of I0 among them."""
    Ip, I0, I1 = (x.astype(np.float32) for x in (Ip, I0, I1))
    inner = np.zeros(I0.shape, bool)
    inner[border:-border, border:-border] = True
    clean = (Ip + I1) / 2
    static = (np.abs(Ip - I1) < 10) & inner
    defect = static & (np.abs(I0 - clean) > 25)
    return inner, static, defect, clean


def metrics(Ip, I0, I1, fw, bw):
    inner, static, defect, clean = masks(Ip, I0, I1)
    I1w, ok = warp(I1, fw)
    m = ok & inner
    photo = float(np.abs(I0.astype(np.float32) - I1w)[m].mean())
    bww, _ = warp(bw, fw)
    fb = np.hypot(*(fw + bww))
    fetch = np.abs(I1w - clean)
    mag = np.hypot(*fw)
    other = static & ~defect & ok
    d = defect & ok
    gy, gx = np.gradient(fw, axis=(1, 2))
    nan = float("nan")
    return {
        "photo": photo,
        "fb_mean": float(fb[m].mean()),
        "fb_gt1": float((fb[m] > 1).mean()),
        "fetch_defect": float(fetch[d].mean()) if d.any() else nan,
        "fetch_static": float(fetch[other].mean()),
        "flow_defect": float(mag[d].mean()) if d.any() else nan,
        "flow_static": float(mag[other].mean()),
        "defect_px": int(d.sum()),
        "static_share": float(static[inner].mean()),
        "smooth": float(np.hypot(gx, gy).mean()),
        "mag": float(mag[inner].mean()),
    }


def flow_rgb(flow, scale):
    mag, ang = cv2.cartToPolar(flow[0].astype(np.float32), flow[1].astype(np.float32))
    hsv = np.zeros((*flow.shape[1:], 3), np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)
    hsv[..., 1] = np.clip(mag / scale * 255, 0, 255).astype(np.uint8)
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mambaofr", required=True, help="MambaOFR checkout (RAFT code and raft-sintel.pth)")
    ap.add_argument("--stack", default="results/flow_stabilization_restitch")
    ap.add_argument("--plan", default="results/flow_stabilization_restitch/plan.json")
    ap.add_argument("--step", type=int, default=3, help="every n-th pair")
    ap.add_argument("--show", type=int, nargs="*", default=[1, 100, 160], help="pairs to draw")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    torch.set_num_threads(4)
    out = Path(args.out)
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    stack = load_frames(args.stack)
    plan = json.loads(Path(args.plan).read_text())
    cuts = set(plan["cuts_after"])
    sample = np.stack([stack.frame(k) for k in range(0, len(stack), 8)])
    lo, hi = np.percentile(sample, [1, 99])  # the window prepare_mambaofr.py uses for MambaOFR's input

    def u8(k):  # what MambaOFR receives, at half resolution
        img = np.clip((stack.frame(k) - lo) / (hi - lo), 0, 1) * 255
        return np.rint(half(img)).astype(np.uint8)

    net, par = load_raft(args.mambaofr), tvl1_params(load_config(None))
    stop = min(args.stop or len(stack) - 1, len(stack) - 1)
    pairs = sorted(set(range(args.start, stop, args.step)) | {p for p in args.show if args.start <= p < stop})
    for n in pairs:
        path = out / "pairs" / f"pair_{n:03d}.json"
        if n in cuts or (n - 1) in cuts or n == 0 or path.exists():  # needs n-1, n, n+1 in one shot
            continue
        Ip, I0, I1 = u8(n - 1), u8(n), u8(n + 1)
        t0 = time.time()
        r_fw, r_bw = raft_flow(net, I0, I1), raft_flow(net, I1, I0)
        t_raft = (time.time() - t0) / 2
        F0, F1 = stack.frame(n).astype(np.float32), stack.frame(n + 1).astype(np.float32)
        t0 = time.time()
        tv = [C.tvl1(a, b, par) for a, b in ((F0, F1), (F1, F0))]  # (dy, dx), full-resolution px
        t_tvl1 = (time.time() - t0) / 2
        t_fw, t_bw = [half(f)[::-1] / 2 for f in tv]  # -> (dx, dy), half-resolution px
        rec = {"pair": n, "raft": metrics(Ip, I0, I1, r_fw, r_bw), "tvl1": metrics(Ip, I0, I1, t_fw, t_bw)}
        rec["raft"]["time"], rec["tvl1"]["time"] = t_raft, t_tvl1
        path.write_text(json.dumps(rec))
        if n in args.show:
            np.savez_compressed(
                out / "pairs" / f"flows_{n:03d}.npz",
                Ip=Ip,
                I0=I0,
                I1=I1,
                raft=r_fw.astype(np.float16),
                tvl1=t_fw.astype(np.float16),
            )
        print(
            n,
            {k: (round(rec[k]["photo"], 2), round(rec[k]["fetch_defect"], 2)) for k in ("raft", "tvl1")},
            flush=True,
        )


def summarize(out):
    out = Path(out)
    recs = [json.loads(p.read_text()) for p in sorted((out / "pairs").glob("pair_*.json"))]
    keys = list(recs[0]["raft"].keys())
    table = {m: {k: float(np.nanmedian([r[m][k] for r in recs])) for k in keys} for m in ("raft", "tvl1")}
    table["pairs"] = len(recs)
    table["raft_better_photo"] = int(sum(r["raft"]["photo"] < r["tvl1"]["photo"] for r in recs))
    table["tvl1_better_fetch"] = int(
        sum(r["tvl1"]["fetch_defect"] < r["raft"]["fetch_defect"] for r in recs if r["raft"]["defect_px"])
    )
    (out / "summary.json").write_text(json.dumps(table, indent=1))
    for f in sorted((out / "pairs").glob("flows_*.npz")):
        z = np.load(f)
        Ip, I0, I1 = z["Ip"], z["I0"], z["I1"]
        r, t = z["raft"].astype(np.float32), z["tvl1"].astype(np.float32)
        _, static, defect, clean = masks(Ip, I0, I1)
        scale = max(np.percentile(np.hypot(*r), 99), np.percentile(np.hypot(*t), 99), 0.5)
        g = lambda x: cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)  # noqa: E731
        fe = lambda fl: g(
            np.clip(np.abs(warp(I1, fl)[0] - clean) * defect / 60 * 255, 0, 255).astype(np.uint8)
        )  # noqa: E731
        ov = g(I0).copy()
        ov[~static] = (ov[~static] * 0.5).astype(np.uint8)
        ov[defect] = (0, 0, 255)
        row1 = np.concatenate([g(I0), flow_rgb(r, scale), flow_rgb(t, scale)], 1)
        row2 = np.concatenate([ov, fe(r), fe(t)], 1)
        img = np.concatenate([row1, row2], 0)
        w, h = I0.shape[1], I0.shape[0]
        labels = [
            "frame",
            f"RAFT flow (sat. {scale:.1f} px)",
            "TV-L1 flow",
            "defects (red), moving parts dimmed",
            "RAFT: |fetched - clean| on defects",
            "TV-L1: |fetched - clean| on defects",
        ]
        for (x, y), s_ in zip(
            [(10, 30), (w + 10, 30), (2 * w + 10, 30), (10, h + 30), (w + 10, h + 30), (2 * w + 10, h + 30)],
            labels,
        ):
            cv2.putText(img, s_, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(img, s_, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"{f.stem}.png"), img)
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "summarize":
        summarize(sys.argv[2])
    else:
        main()
