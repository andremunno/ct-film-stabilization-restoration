"""Decoys: persistent marks that move with the scene and must be kept.

Upstream MambaOFR degrades a clean clip by blending a new random template into every frame
(``degradation_video_list_4``): every thin dark mark that is not in the target is a defect, so the
network learns "looks like a defect -> remove", and on our roll it erases marks that belong to the
drawing (frame 134). A decoy is drawn from the same template folders, blended with the same
function at the same step (before blur, noise, JPEG and downsampling), but it stays for the whole
clip, carried by the motion of the scene, and it is also in the target. A mark's look then says
nothing about what to do with it; only its behaviour in time does: in one frame only -> defect,
persistent with the scene -> content.

Decoys are not taken from 001 (moving lines) and 008 (the roll's scan fields): those defects are
fixed in the frame and persistent, the case a decoy must not teach to keep. A decoy moves with the
scene, a scan artefact does not.

``degrade_clip`` reproduces upstream ``degradation_video_list_4`` exactly when no decoy is given:
the decoy is drawn beforehand with its own seed and its blending uses no random numbers, so a
sample with a decoy has the same defects and degradation as the same sample without one.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

DECOY_FOLDERS = ("002", "003", "004", "005", "006", "007", "009", "011", "012")
MARK = 15  # grey levels from the template background that count as a mark
MIN_MARK_PX = 40  # a decoy layer must hold at least this many mark pixels
MAX_TRIES = 10  # template draws before giving up on a decoy for a clip


class rng_scope:
    """Run a block with Python's and numpy's global generators seeded, then restore them."""

    def __init__(self, seed: int):
        self.seed = seed

    def __enter__(self):
        self.state = random.getstate(), np.random.get_state()
        random.seed(self.seed)
        np.random.seed(self.seed % 2**32)

    def __exit__(self, *exc):
        random.setstate(self.state[0])
        np.random.set_state(self.state[1])
        return False


def blend(image_pil, texture_pil, mode: int, opacity: float):
    """Upstream ``texture_blending`` with a fixed mode and opacity (no random numbers)."""
    from PIL import Image
    from VP_code.data.Data_Degradation.blend_modes import addition, multiply, subtract

    image = np.array(image_pil.convert("RGBA")).astype(float)
    texture = np.array(texture_pil.convert("RGBA")).astype(float)
    out = (addition, subtract, multiply)[mode](image, texture, opacity=opacity)
    return Image.fromarray(np.uint8(out)[:, :, :3]).convert("L")


def scene_maps(grey: list[np.ndarray], flow_fn) -> list[np.ndarray]:
    """For each frame j, where each pixel came from in frame 0: (h, w, 2) float32 maps (x, y).

    ``flow_fn(a, b)`` returns the flow from grey frame a to b on the grid of a, (2, h, w), (dy, dx), px.
    Frame j samples frame j-1 at p + bw_j(p); maps are composed so the layer is resampled once.
    """
    h, w = grey[0].shape
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    maps = [np.dstack([gx, gy])]
    for j in range(1, len(grey)):
        bw = flow_fn(grey[j], grey[j - 1])  # frame j -> j-1, on the grid of j
        x, y = (gx + bw[1]).astype(np.float32), (gy + bw[0]).astype(np.float32)
        prev = maps[-1]
        mx = cv2.remap(prev[..., 0], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        my = cv2.remap(prev[..., 1], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        maps.append(np.dstack([mx, my]))
    return maps


def make_decoy(crops: list[np.ndarray], templates: list[str], seed: int, flow_fn) -> dict:
    """One decoy for a clip: a template layer carried through the frames by the scene motion.

    ``crops`` are the clean frames as upstream reads them (BGR float in [0, 1]); ``templates``
    the candidate template paths (only DECOY_FOLDERS are used). Returns the per-frame layers (PIL L),
    the blending mode and opacity, and the template used; None if no draw stays in view in every frame.
    """
    from PIL import Image
    from VP_code.data.Data_Degradation.texture_augmentation import texture_generator
    from VP_code.data.Data_Degradation.util import transfer_1

    pool = [t for t in templates if Path(t).parent.name in DECOY_FOLDERS]
    if not pool:
        raise ValueError("no decoy templates (folders %s)" % ", ".join(DECOY_FOLDERS))
    h, w = crops[0].shape[:2]
    grey = [np.array(transfer_1(c)) for c in crops]
    maps = scene_maps(grey, flow_fn)
    for attempt in range(MAX_TRIES):
        with rng_scope(seed + 104729 * attempt):
            for _ in range(20):  # a crop of a template can be empty: draw again until it holds a mark
                path = random.choice(sorted(pool))
                folder = Path(path).parent.name
                layer0 = np.array(texture_generator(Image.open(path).convert("L"), folder, h, w))
                if (np.abs(layer0.astype(np.int16) - int(np.median(layer0))) > MARK).sum() >= MIN_MARK_PX:
                    break
            mode = 0 if folder == "011" else random.randint(0, 2)
            opacity = random.uniform(0.6, 1.0)
        background = float(np.median(layer0))
        warped = [
            cv2.remap(
                layer0,
                m[..., 0],
                m[..., 1],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=background,
            )
            for m in maps
        ]
        # the mark must stay in view in every frame: one that leaves the crop after a frame or two
        # would look like a defect while the target keeps it
        visible = [int((np.abs(wl.astype(np.int16) - int(background)) > MARK).sum()) for wl in warped]
        if min(visible) >= MIN_MARK_PX // 2:
            break
    else:
        return None
    layers = [Image.fromarray(wl) for wl in warped]
    return dict(layers=layers, mode=mode, opacity=opacity, template=path, background=background)


def degrade_clip(
    video_list,
    texture_url,
    decoy: dict | None = None,
    templates: list[str] | None = None,
    extras: bool = False,
):
    """Upstream ``degradation_video_list_4``, with an optional decoy in input and target.

    Same random draws in the same order as upstream (the decoy uses none), so without a decoy the
    output is upstream's, and with one the defects and degradation are unchanged. ``templates``
    restricts the defect templates (default: every file under ``texture_url``, as upstream).
    With ``extras`` also returns, per frame, the clean frame, the frame with the decoy and the frame
    with decoy and defect, all before degradation (uint8 grey), for masks and benchmarks.
    """
    from PIL import Image
    from VP_code.data.Data_Degradation import util as U

    texture_templates = templates if templates is not None else U.getfilelist(texture_url)
    degraded, gt, ex = [], [], {"clean": [], "with_decoy": [], "with_defect": []}

    distortion_types = ["blur", "noise", "jpeg", "downsample"]
    distortion_sequence = np.random.permutation(len(distortion_types))
    distortion_degree = {
        "type_value": random.random(),
        "l1_value": random.random(),
        "l2_value": random.random(),
        "angle_value": random.random(),
        "shape_value": random.randint(2, 11),
        "noise_std": random.uniform(5.0 / 255.0, 10.0 / 255.0),
        "jpeg_quality": random.randint(40, 100),
        "rnum": np.random.rand(),
        "up_scale": random.uniform(1, 2),
        "down_scale": random.uniform(0.5 / 4, 1),
    }
    distortion_probability = [random.uniform(0, 1) for _ in range(4)]

    moving_line_flag = False
    if random.uniform(0, 1) < 0.2:
        moving_line_flag = True
        if templates is None:
            lines = U.getfilelist_001(texture_url)
        else:
            lines = [t for t in texture_templates if Path(t).parent.name == "001"]
        selected_texture_url = random.sample(lines, 1)[0]
        texture_pil = Image.open(selected_texture_url).convert("L")
        mode = random.randint(0, 2)
        last_texture = None

    for j, x in enumerate(video_list):
        frame_pil = U.transfer_1(x)
        clean = np.array(frame_pil)
        if decoy is not None:
            frame_pil = blend(frame_pil, decoy["layers"][j], decoy["mode"], decoy["opacity"])
        frame_cv2 = U.transfer_2(frame_pil.convert("RGB"))
        GT_cv2 = U.add_sharpening(frame_cv2)

        if not moving_line_flag:
            selected_texture_url = random.sample(texture_templates, 1)[0]
            folder_name = selected_texture_url.split("/")[-2]
            texture_pil = Image.open(selected_texture_url).convert("L")
            x1 = U.texture_blending(frame_pil, texture_pil, folder_name)
        else:
            x1, last_texture = U.moving_line_texture_blending(
                frame_pil, texture_pil, last_texture, "001", mode
            )

        x2 = U.degradation_v3(x1, distortion_sequence, distortion_degree, distortion_probability)
        x3 = U.color_jitter(x2).convert("RGB")
        degraded.append(U.transfer_2(x3))
        gt.append(GT_cv2)
        if extras:
            ex["clean"].append(clean)
            ex["with_decoy"].append(np.array(frame_pil))
            ex["with_defect"].append(np.array(x1))
    return (degraded, gt, ex) if extras else (degraded, gt)
