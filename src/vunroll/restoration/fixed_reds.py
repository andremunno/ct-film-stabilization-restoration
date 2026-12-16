"""Fine-tuning MambaOFR with a precomputed flow: fixed degraded REDS samples.

Upstream MambaOFR degrades every training clip on the fly and aligns its frames with a
frozen RAFT (``comp_flow`` runs under ``torch.no_grad``). Our TV-L1 is too slow to run
inside the data loader (already CPU-bound by the degradation model), so for the flow
experiment the training samples are made once (scripts/restoration/make_fixed_reds.py):

    sample_NNNNNN.npz
        lq   (t, h, w) uint8   degraded frames (upstream degrades in grey, then repeats to RGB)
        gt   (t, h, w) uint8   sharpened clean frames (upstream target)
        fw   (t-1, 2, h/2, w/2) float16  frame j -> j+1 on the grid of j,   (dy, dx), crop px
        bw   (t-1, 2, h/2, w/2) float16  frame j+1 -> j on the grid of j+1, (dy, dx), crop px
        clip, frames             where the sample comes from

Flows are TV-L1 on the degraded frames with the settings used on the roll
(configs/flow_baseline.json), stored at half resolution as for the roll
(scripts/restoration/prepare_mambaofr.py). The RAFT control trains on the same samples and
ignores ``fw``/``bw``: the two runs differ only by the flow.

``FixedREDS`` returns what the upstream trainer expects (``lq``, ``gt``: (t, 3, h, w) in
[-1, 1]) plus, with ``flow: tvl1``, MambaOFR's ``forward_flow``/``backward_flow`` for the
sample (``fflow``, ``bflow``: (t-1, 2, h, w), channels (dx, dy)), flipped and transposed
together with the frames.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from vunroll.flow import classical as C
from vunroll.flow.pipeline import half


def pair_flows(I0: np.ndarray, I1: np.ndarray, par: C.TVL1Params) -> tuple[np.ndarray, np.ndarray]:
    """(fw, bw) for one pair of grey frames: (2, h/2, w/2) (dy, dx) float16, as on the roll."""
    I0, I1 = I0.astype(np.float32), I1.astype(np.float32)
    fw, bw = C.tvl1(I0, I1, par), C.tvl1(I1, I0, par)
    return half(fw).astype(np.float16), half(bw).astype(np.float16)


def clip_flows(frames: np.ndarray, par: C.TVL1Params) -> tuple[np.ndarray, np.ndarray]:
    """fw, bw (t-1, 2, h/2, w/2) for consecutive frames (t, h, w)."""
    out = [pair_flows(frames[j], frames[j + 1], par) for j in range(len(frames) - 1)]
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


def upsample(flow_dydx: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """(2, h, w) (dy, dx) on any grid -> (H, W, 2) (dx, dy) float32 on ``shape`` (values unchanged)."""
    import cv2

    H, W = shape
    f = np.asarray(flow_dydx, np.float32)
    dx = cv2.resize(f[1], (W, H), interpolation=cv2.INTER_LINEAR)
    dy = cv2.resize(f[0], (W, H), interpolation=cv2.INTER_LINEAR)
    return np.stack([dx, dy], axis=-1)


def augment(imgs: list[np.ndarray], flows: list[np.ndarray], hflip: bool, vflip: bool, rot90: bool):
    """Upstream's flip/transpose augmentation (VP_code.utils.data_util.augment), frames and flows together.

    Images are (h, w) or (h, w, c); flows (h, w, 2) with channels (dx, dy) in px.
    """

    def img(a):
        if hflip:
            a = a[:, ::-1]
        if vflip:
            a = a[::-1]
        if rot90:
            a = a.swapaxes(0, 1)
        return np.ascontiguousarray(a)

    def flo(f):
        f = f.copy()
        if hflip:
            f = f[:, ::-1]
            f[..., 0] *= -1
        if vflip:
            f = f[::-1]
            f[..., 1] *= -1
        if rot90:
            f = f.swapaxes(0, 1)[..., [1, 0]]
        return np.ascontiguousarray(f)

    return [img(a) for a in imgs], [flo(f) for f in flows]


class FixedREDS:
    """Training dataset over fixed samples (torch Dataset protocol; torch imported lazily)."""

    def __init__(self, data_config: dict):
        self.cfg = data_config
        self.files = sorted(Path(data_config["dataroot_fixed"]).glob("sample_*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no sample_*.npz in {data_config['dataroot_fixed']}")
        self.flow = data_config.get("flow", "raft")
        if self.flow not in ("raft", "tvl1"):
            raise ValueError(f"flow must be raft or tvl1, not {self.flow}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        import torch

        z = np.load(self.files[index])
        lq, gt = z["lq"], z["gt"]
        t, h, w = lq.shape
        imgs = list(lq) + list(gt)
        flows = []
        if self.flow == "tvl1":
            flows = [upsample(f, (h, w)) for f in z["bw"]] + [upsample(f, (h, w)) for f in z["fw"]]
        use_flip, use_rot = self.cfg.get("use_flip", True), self.cfg.get("use_rot", True)
        hflip = use_flip and random.random() < 0.5
        vflip = use_rot and random.random() < 0.5
        rot90 = use_rot and random.random() < 0.5
        imgs, flows = augment(imgs, flows, hflip, vflip, rot90)

        x = torch.from_numpy(np.stack(imgs).astype(np.float32) / 255.0)[:, None].repeat(1, 3, 1, 1)
        if self.cfg.get("normalizing", True):
            x = x * 2 - 1  # transforms.Normalize((0.5,)*3, (0.5,)*3)
        out = {"lq": x[:t], "gt": x[t:], "key": f"{z['clip']}/{int(z['frames'][t // 2]):08d}"}
        if self.flow == "tvl1":
            f = torch.from_numpy(np.stack(flows)).permute(0, 3, 1, 2).contiguous()  # (2(t-1), 2, H, W)
            out["fflow"], out["bflow"] = (
                f[: t - 1],
                f[t - 1 :],
            )  # MambaOFR forward = our bw, backward = our fw
        return out
