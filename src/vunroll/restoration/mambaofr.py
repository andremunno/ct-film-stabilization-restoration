"""Feed our own optical flow to MambaOFR in place of RAFT.

MambaOFR (Mao et al., CVPR 2025) aligns neighbouring frames with flow from a
frozen RAFT, computed inside ``Video_Backbone.comp_flow(lrs)``, which returns

    forward_flow[:, j]   frame start+j+1 -> start+j,   on the grid of frame start+j+1
    backward_flow[:, j]  frame start+j   -> start+j+1, on the grid of frame start+j

as (n, t-1, 2, H, W) tensors, channels (dx, dy), in pixels of the input frames
(``flow_warp(x, f)`` samples x at p + f(p)). ``use_precomputed_flow`` replaces
that method so the network uses flows set on ``net.precomputed_flow`` instead.

Our flows (scripts/restoration/prepare_mambaofr.py) are TV-L1 on the stabilized
frames, stored per pair as ``pair_NNN.npz`` with
    fw  frame n -> n+1 on the grid of n     (= MambaOFR backward_flow)
    bw  frame n+1 -> n on the grid of n+1   (= MambaOFR forward_flow)
each (2, h, w) = (dy, dx) float16 at half resolution, values in full-resolution px.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def to_network_layout(flow_dydx, shape):
    """(2, h, w) (dy, dx) in full-res px, any grid size -> torch (2, H, W) (dx, dy) on ``shape``."""
    t = torch.from_numpy(np.asarray(flow_dydx, np.float32))[[1, 0]][None]
    if tuple(t.shape[-2:]) != tuple(shape):
        t = F.interpolate(t, size=tuple(shape), mode="bilinear", align_corners=False)
    return t[0]


class FlowBank:
    """Precomputed pair flows, read on demand."""

    def __init__(self, directory):
        self.dir = Path(directory)

    def pair(self, n):
        return np.load(self.dir / f"pair_{n:03d}.npz")

    def window(self, frames, shape):
        """MambaOFR's (forward_flow, backward_flow) for consecutive global frame indices."""
        fw, bw = [], []
        for n in frames[:-1]:
            z = self.pair(n)
            fw.append(to_network_layout(z["fw"], shape))
            bw.append(to_network_layout(z["bw"], shape))
        return torch.stack(bw)[None], torch.stack(fw)[None]


def use_precomputed_flow(net):
    """Make ``net.comp_flow`` return ``net.precomputed_flow`` instead of running RAFT."""

    def comp_flow(lrs):
        forward_flow, backward_flow = net.precomputed_flow
        return forward_flow.to(lrs.device, lrs.dtype), backward_flow.to(lrs.device, lrs.dtype)

    net.comp_flow = comp_flow
    return net


def chunked_raft(net, pairs=1):
    """Make ``net.comp_flow`` run MambaOFR's RAFT on ``pairs`` frame pairs at a time.

    Upstream runs RAFT on all t-1 pairs of the window as one batch; at the roll's resolution
    (1593x1175, padded to 1600x1216) the all-pairs correlation alone is ~3.7 GB per pair, so a
    20-frame window needs ~70 GB. Same inputs, same calls (iters=24, test_mode, inputs x255),
    so the flows are the ones upstream computes.
    """
    import torch

    raft = net.spynet

    def comp_flow(lrs):
        n, t, c, h, w = lrs.size()
        nxt = lrs[:, 1:].reshape(-1, c, h, w)
        cur = lrs[:, :-1].reshape(-1, c, h, w)
        fw, bw = [], []
        with torch.no_grad():
            for i in range(0, nxt.shape[0], pairs):
                fw.append(
                    raft(nxt[i : i + pairs] * 255, cur[i : i + pairs] * 255, iters=24, test_mode=True)[1]
                )
                bw.append(
                    raft(cur[i : i + pairs] * 255, nxt[i : i + pairs] * 255, iters=24, test_mode=True)[1]
                )
        return torch.cat(fw).view(n, t - 1, 2, h, w), torch.cat(bw).view(n, t - 1, 2, h, w)

    net.comp_flow = comp_flow
    return net


def pad_to_multiple(x, multiple=64):
    """Centred zero padding of the last two axes, as MambaOFR's test script does."""
    h, w = x.shape[-2:]
    ph, pw = -h % multiple, -w % multiple
    pad = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
    shape = x.shape
    x = F.pad(x.reshape(-1, *shape[-3:]), pad).reshape(*shape[:-2], h + ph, w + pw)
    return x, pad


def unpad(x, pad):
    left, right, top, bottom = pad
    h, w = x.shape[-2:]
    return x[..., top : h - bottom, left : w - right]


def windows(n_frames, length, margin):
    """Overlapping temporal windows over one shot and the frames each one keeps.

    Returns (start, stop, keep_start, keep_stop): frames within ``margin`` of a
    window edge are taken from the neighbouring window, except at the shot ends.
    """
    if n_frames <= length:
        return [(0, n_frames, 0, n_frames)]
    step = length - 2 * margin
    starts = list(range(0, n_frames - length, step)) + [n_frames - length]
    out, done = [], 0
    for s in starts:
        e = s + length
        keep_stop = n_frames if e == n_frames else e - margin
        out.append((s, e, done, keep_stop))
        done = keep_stop
    return out
