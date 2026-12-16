import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vunroll.restoration.mambaofr import (  # noqa: E402
    FlowBank,
    pad_to_multiple,
    to_network_layout,
    unpad,
    use_precomputed_flow,
    windows,
)


@pytest.mark.parametrize("n,length,margin", [(5, 20, 3), (20, 20, 3), (130, 20, 3), (87, 12, 2)])
def test_windows_keep_every_frame_once_away_from_edges(n, length, margin):
    ws = windows(n, length, margin)
    kept = [k for s, e, a, b in ws for k in range(a, b)]
    assert kept == list(range(n))
    for s, e, a, b in ws:
        assert e - s == min(n, length) and s <= a < b <= e
        assert a == 0 or a - s >= margin
        assert b == n or e - b >= margin


def test_flow_bank_maps_our_pairs_to_mambaofr_directions(tmp_path):
    for n in range(3):  # fw: (dy, dx) = (n, 10 + n); bw: the opposite
        fw = np.stack([np.full((4, 6), n), np.full((4, 6), 10 + n)]).astype(np.float16)
        np.savez(tmp_path / f"pair_{n:03d}.npz", fw=fw, bw=-fw)
    forward_flow, backward_flow = FlowBank(tmp_path).window([1, 2, 3], (8, 12))
    assert forward_flow.shape == backward_flow.shape == (1, 2, 2, 8, 12)
    # backward_flow[:, j] = frame j -> j+1 = our fw, channels (dx, dy)
    assert backward_flow[0, 0, :, 0, 0].tolist() == [11.0, 1.0]
    assert backward_flow[0, 1, :, 0, 0].tolist() == [12.0, 2.0]
    # forward_flow[:, j] = frame j+1 -> j = our bw
    assert forward_flow[0, 0, :, 0, 0].tolist() == [-11.0, -1.0]


def test_layout_resizes_without_rescaling_values():
    f = to_network_layout(np.stack([np.full((3, 5), 2.0), np.full((3, 5), -1.0)]), (6, 10))
    assert f.shape == (2, 6, 10) and float(f[0].mean()) == -1.0 and float(f[1].mean()) == 2.0


def test_pad_unpad_round_trip_and_flow_hook():
    x = torch.randn(1, 3, 3, 70, 100)
    p, pad = pad_to_multiple(x)
    assert p.shape[-2:] == (128, 128) and torch.equal(unpad(p, pad), x)

    class Net:
        def comp_flow(self, lrs):
            raise AssertionError("RAFT must not run")

    net = use_precomputed_flow(Net())
    net.precomputed_flow = (torch.ones(1, 2, 2, 4, 4), torch.zeros(1, 2, 2, 4, 4))
    f, b = net.comp_flow(torch.zeros(1, 3, 3, 4, 4))
    assert float(f.sum()) == 64 and float(b.sum()) == 0


def test_chunked_raft_matches_one_batch():
    """RAFT one pair at a time gives the same flows as upstream's single batch."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from vunroll.restoration.mambaofr import chunked_raft

    def fake_raft(a, b, iters, test_mode):  # depends on each pair only, like RAFT
        flow = torch.stack([(a - b).mean(1), (a * b).mean(1)], 1) / 255
        return None, flow

    lrs = torch.rand(2, 5, 3, 16, 24) * 2 - 1
    n, t, c, h, w = lrs.shape
    nxt, cur = lrs[:, 1:].reshape(-1, c, h, w), lrs[:, :-1].reshape(-1, c, h, w)
    ref_fw = fake_raft(nxt * 255, cur * 255, 24, True)[1].view(n, t - 1, 2, h, w)
    ref_bw = fake_raft(cur * 255, nxt * 255, 24, True)[1].view(n, t - 1, 2, h, w)
    for pairs in (1, 3):
        net = chunked_raft(SimpleNamespace(spynet=fake_raft), pairs)
        fw, bw = net.comp_flow(lrs)
        assert torch.allclose(fw, ref_fw) and torch.allclose(bw, ref_bw)
