"""Stabilize a roll with flowlock (vunroll.stabilization.flowlock + pathsolve).

The steps match the method description in flowlock.py; each one reads and
updates --out (transforms.npz, local_fields.npy, plan.json):

    python scripts/stabilize_flow.py estimate   # 1-2. shot cuts, pair affines chained per shot
    python scripts/stabilize_flow.py path --source data/frames/restitch_borderlock_padded
                                                # 3.   global path per shot (removes drift)
    python scripts/stabilize_flow.py fields     # 4.   local fields; prints the margin the source needs
    python scripts/stabilize_flow.py render --source data/frames/restitch_borderlock_padded
                                                # 5.   stabilized uint16 stack

'all' runs steps 1-4. If the printed margin exceeds the padded export, re-export the
frames with it first (scripts/export_frames.py --pad-y --pad-x).
Settings: configs/stabilization_flow.json.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from numpy.lib.format import open_memmap

from vunroll.io.flow import load_flow
from vunroll.io.frames import load_frames
from vunroll.stabilization import flowlock as fl
from vunroll.stabilization import pathsolve as ps

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "stabilization_flow.json"


def padding_of(frames):
    pad = frames.meta.get("pad", {})
    return pad.get("y", 0), pad.get("x", 0)


def read_plan(out):
    return json.loads((out / "plan.json").read_text())


def write_plan(out, plan):
    (out / "plan.json").write_text(json.dumps(plan, indent=1))


def step_estimate(args, cfg):
    """Steps 1-2: shot cuts, then a RANSAC affine per pair, chained within each shot."""
    frames, flow, out = load_frames(args.frames), load_flow(args.flow), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n, (h, w) = len(frames), frames.shape[1:]
    ds = cfg["cuts"]["downsample"]
    small = lambda k: cv2.resize(frames.frame(k), (w // ds, h // ds), interpolation=cv2.INTER_AREA)
    indicators = [fl.pair_indicators(flow.pair(k), small(k), small(k + 1)) for k in range(n - 1)]
    cuts = fl.find_cuts(indicators, cfg["cuts"])

    pairs, affine_ok = np.repeat(np.eye(3)[None], n - 1, 0), []
    for k in range(n - 1):
        ok = None
        if k not in cuts:
            points, f = fl.flow_points(flow.pair(k), cfg["affine"]["grid_stride"])
            pairs[k], ok = fl.pair_affine(points, f, cfg["affine"])
        affine_ok.append(ok)
    chained = fl.locked_affines(pairs, cuts, n, (h, w))

    np.savez(out / "transforms.npz", pair_transforms=pairs, chained=chained, output_to_input=chained)
    plan = {
        "cuts_after": cuts,
        "shots": fl.shots(n, cuts),
        "pairs": [{**r, "affine_ok": ok} for r, ok in zip(indicators, affine_ok)],
    }
    write_plan(out, plan)
    print(json.dumps({"cuts_after": cuts, "shots": plan["shots"]}))


def step_path(args, cfg):
    """Step 3: correct the chained affines of each shot with long-range flow (pathsolve)."""
    c, out = cfg["path"], Path(args.out)
    source = load_frames(args.source)
    shape = load_frames(args.frames).shape[1:]
    z = dict(np.load(out / "transforms.npz"))
    plan = read_plan(out)
    images, valids = ps.prestabilize(source, z["chained"], shape, padding_of(source), c["scale"])
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    final, report = z["chained"].copy(), []
    for a, b in plan["shots"]:
        edges = ps.lag_edges(a, b, c["lags"])
        matches = []
        for i, j in edges:
            m = ps.measure_edge(images[i], images[j], valids[i], valids[j], c, dis)
            if m is not None:
                matches.append((i - a, j - a, *m))
        if b - a < 2 or not matches:
            continue
        D, residual = ps.solve_shot(b - a, matches, float(np.hypot(*shape)), c)
        paths = z["chained"][a:b] @ np.linalg.inv(D)
        final[a:b] = paths @ fl.shot_reference(paths, shape)
        report.append({"shot": [a, b], "edges": len(edges), "used": len(matches), "residual_px": residual})
    np.savez(out / "transforms.npz", **{**z, "output_to_input": final})
    plan["path"] = report
    write_plan(out, plan)
    print(json.dumps(report))


def step_fields(args, cfg):
    """Step 4: damped local field per frame, then the margin the source frames need."""
    c, out = cfg["local"], Path(args.out)
    frames, flow = load_frames(args.frames), load_flow(args.flow)
    n, shape = len(frames), frames.shape[1:]
    plan = read_plan(out)
    affines = np.load(out / "transforms.npz")["output_to_input"]
    s = c["save_stride"]
    fields = open_memmap(
        out / "local_fields.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n, 2, -(-shape[0] // s), -(-shape[1] // s)),
    )
    field = np.zeros((2, *shape), np.float32)
    fields[0] = 0
    for k, row in enumerate(plan["pairs"]):
        if k in plan["cuts_after"]:
            field, row["field"] = np.zeros_like(field), "cut"
        else:
            points, f = fl.flow_points(flow.pair(k), c["grid_stride"])
            new, _, reason = fl.update_field(field, affines[k], affines[k + 1], points, f, c)
            field, row["field"] = (c["rho"] * new).astype(np.float32), reason or "ok"
        fields[k + 1] = field[:, ::s, ::s]
    fields.flush()
    maps = fl.Maps(affines, np.load(out / "local_fields.npy", mmap_mode="r"), shape)
    pad = fl.required_padding(maps, n, **cfg["padding"])
    plan["padding"] = {"y": pad[0], "x": pad[1]}
    write_plan(out, plan)
    print(json.dumps({"padding": plan["padding"]}))


def step_render(args, cfg):
    """Step 5: sample every source frame once at the final maps."""
    out = Path(args.out)
    reference, source = load_frames(args.frames), load_frames(args.source)
    n, shape = len(reference), reference.shape[1:]
    maps = fl.Maps.load(out / "transforms.npz", out / "local_fields.npy", shape)
    stack = open_memmap(out / "frames_uint16.npy", mode="w+", dtype=np.uint16, shape=(n, *shape))
    valid = open_memmap(out / "valid_masks.npy", mode="w+", dtype=bool, shape=(n, *shape))
    for k in range(n):
        image, valid[k] = fl.render(source.frame(k), maps.coords(k), padding_of(source))
        stack[k] = np.clip(np.rint(image / source.scale), 0, 65535)
    stack.flush()
    valid.flush()
    meta = {
        **reference.meta,
        "stack": "frames_uint16.npy",
        "shape": [n, *shape],
        "stabilization": {
            "method": "flowlock",
            "source": str(Path(args.source).resolve()),
            "valid_masks": "valid_masks.npy",
            "config": cfg,
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{n} frames -> {out}, valid area {valid.mean():.4f}")


STEPS = {"estimate": [step_estimate], "path": [step_path], "fields": [step_fields], "render": [step_render]}
STEPS["all"] = STEPS["estimate"] + STEPS["path"] + STEPS["fields"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=tuple(STEPS))
    ap.add_argument("--frames", default="data/frames/restitch_borderlock")
    ap.add_argument("--flow", default="data/flow/restitch_borderlock")
    ap.add_argument("--source", help="(padded) frames for 'path' and 'render'; default --frames")
    ap.add_argument("--out", default="results/flow_stabilization_restitch")
    ap.add_argument("--config", default=str(CONFIG))
    args = ap.parse_args()
    args.source = args.source or args.frames
    cfg = json.loads(Path(args.config).read_text())
    for step in STEPS[args.step]:
        step(args, cfg)
