# Optical flow: how it works

Entry point: `vunroll.flow.pipeline.flow_pair(I0, I1)` → flow, per-component
uncertainty, character mask, global shift. Settings: `configs/flow_baseline.json`.

| Step | Code | What it does |
|---|---|---|
| Pre-processing | `classical.preprocess` | Gaussian σ = 2 px (CT noise), then structure-texture `I − 0.95·ROF(I)` (brightness drift) |
| Flow | `classical.tvl1` | TV-L1 (scikit-image), λ = 5, half resolution, upsampled and ×2 |
| Confidence | `confidence.indicators` | forward-backward error, photometric residual, temporal change, structure tensor |
| Predicted error | `pipeline.flow_pair` | `exp(w0 + Σ wk log indicator_k)`, weights fitted on synthetic pairs |
| Character mask | `masks.character_mask` | dark regions moving relative to the background (after NCC global shift) |
| Independent check | `patch_ncc.patch_shifts` | NCC of 96 px patches on smoothed frames, ±24 px, sub-pixel peak |

**Synthetic pairs** (`synthetic.warps.make_pair`): a real frame `I1` is sampled at
`x + d(x)` to give `I0`, so the true flow `d` is exact. `d` = affine + smooth
waves + seam bands; dark silhouettes moving 10-60 px as a separate layer;
brightness drift; independent CT-level noise on each frame. Deterministic from the seed.

**Whole roll**: `scripts/run_flow_roll.py` (≈ 20 s per pair on CPU, restartable,
half resolution, float16), loaded with `vunroll.io.flow.load_flow`.

**Adding a method** (e.g. RAFT): add `I0, I1 -> flow` to `METHODS` in
`experiments/bench_roll.py`, run it on the test group; for real frames compute its
flow for all pairs and run `experiments/real_agreement_roll.py`.

Why these choices, and what did not work: `docs/notes/`.
