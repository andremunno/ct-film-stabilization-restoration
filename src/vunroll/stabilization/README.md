# flowlock: stabilization of virtually unrolled film

Input: the frames cut from an unrolled strip, each one shifted, slightly rotated, scaled and bent in its own way.
Output: the same frames with the background standing still, shot by shot. No perforations, no printed border, no
optical scan and no character masks are needed.

## The idea in five lines

1. **Find the shots.** A cut is a pair of frames with no reliable optical flow and unrelated edges.
2. **Motion of each pair.** Fit one affine to the reliable flow between frames *n* and *n+1*; chain them.
3. **Global path.** A chain adds up small errors into a slow drift. So also compare frames 2, 4, ... 64 apart and
   correct all the affines of the shot together, so that every frame agrees with all the others.
4. **Local wobble.** What an affine cannot explain is removed by a small, smooth displacement field.
5. **Render once.** The affine and the field are combined, and every output pixel is read once from the raw frame.

In formulas, output pixel `p` of frame `n` is read at `B_n(p) = A_n(p + F_n(p))`.

## One transformation per frame, or many?

- `A_n` (steps 2-3) is **one affine for the whole frame**: 6 numbers, the same for every pixel.
- `F_n` (step 4) is **not** the same everywhere: it bends the frame smoothly, over about 120 px, where the unrolled
  strip is bent. On the Mickey roll it moves a pixel by 2.8 px (median), less than 14 px for 95 % of them.
- To use a single transformation per frame and nothing else, stop after step 3: run `estimate` and `path`, and skip
  `fields`. The drift is the same (1.0-1.5 px); consecutive frames move by 2.5 px instead of 1.8 px.

## What "border" means in step 3

Two different things:

- **Margin of the source.** Moving a frame uncovers its edges. So the frames are cut from the strip with a margin
  (260 px along the film, 150 px across) and read from there: the output has no black wedges. `fields` prints the
  margin that a roll needs.
- **Border that is not measured.** The edges of the film picture do not belong to the scene: they move with the film,
  not with the background. Points closer to the frame edge than **6 % of its height or width** (`path.interior`) are
  not used to compute the path, nor are points that fall outside the raw frame. They are still stabilized.

## Use

```bash
python scripts/run_flow_roll.py                      # optical flow of all pairs (about 7 s per pair on a CPU core)
python scripts/stabilize_flow.py all    --source data/frames/restitch_borderlock_padded     # steps 1-4
python scripts/stabilize_flow.py render --source data/frames/restitch_borderlock_padded     # step 5
```

Results are in `--out`: `transforms.npz` (`output_to_input`: the affines), `local_fields.npy` (the fields),
`plan.json` (shots, checks) and, after `render`, `frames_uint16.npy`. Settings: `configs/stabilization_flow.json`.

| File | What |
|---|---|
| `flowlock.py` | steps 1, 2, 4 and 5 |
| `pathsolve.py` | step 3 |
| `fields.py` | smooth field from scattered displacements |
| `drift.py`, `metrics.py` | measurements, with a patch matcher that the method does not use |
| `flow_audit.py` | flow left after a stage, and its coverage |
| `ncc_baseline/` | the earlier patch-matching method |

## How well it works

| Background drift (RMS, px) | Frames 0-129 | Frames 130-216 |
|---|---|---|
| Border lock of K. Li (our input) | 36.3 | 37.2 |
| vid.stab, the stabilizer of ffmpeg | 27.6 | 9.4 |
| Patch matching, our first version | 18.4 | 16.1 |
| **flowlock** | **1.9** | **1.0** |

On two shots of a public film ([`experiments/public_film.py`](../../../experiments/public_film.py); RMS, px):

| | Trucks, an unsteady film: motion of the still bushes | Sign, with a known shake: true error |
|---|---|---|
| Input | 19.6 | 19.9 |
| vid.stab, better of two modes | 25.7 | 3.0 |
| flowlock, one affine per frame (steps 1-3) | **0.9** | 2.7 |
| flowlock, with the local field (steps 1-4) | 4.5 | **1.9** |

The local field is made for strips that are bent. On ordinary film it can follow the moving objects: stop after step 3.

## Limits

The background must have some texture. It locks each shot, so it would also cancel a real movement of the camera. Cuts, pair affines and field still have thresholds in pixels.

Full description and all measurements: [docs/stabilization.md](../../../docs/stabilization.md).
