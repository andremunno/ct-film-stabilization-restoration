# Experiments

Analyses behind the choices of the project. None is needed to run the pipeline. They write to `results/`.
Unless noted they were run on the first strip (`gtfree_borderlock`), and their defaults point there, so that
the recorded numbers can be reproduced.

| Script | Question | Recorded in |
|---|---|---|
| `compare_motion_ct_optical.py` | How much more do the CT frames move than the optical scan? | [flow_results.md](../docs/flow_results.md) |
| `bench_synthetic.py` | Which classical flow, with which settings? (Farnebäck, TV-L1) | [flow_choice.md](../docs/notes/flow_choice.md) |
| `bench_roll.py` | Error of a flow method on synthetic pairs from the whole roll | [flow_benchmark.md](../docs/notes/flow_benchmark.md) |
| `validate_flow_vs_ncc.py`, `real_agreement_roll.py` | Does the flow agree with patch matching on real pairs? | [flow_benchmark.md](../docs/notes/flow_benchmark.md) |
| `eval_confidence.py`, `confidence_real_check.py` | Does the predicted flow error rank the true one? | [flow_choice.md](../docs/notes/flow_choice.md) |
| `summarize_flow_roll.py` | Sanity checks of the flow of the whole roll | [flow_results.md](../docs/flow_results.md) |
| `flow_coverage.py` | Is the flow reliable where the NCC affine fit fails? | [stabilization.md](../docs/stabilization.md) |
| `stabilization_ablation.py` (restitched roll) | What does each step of the stabilization bring, against the NCC baseline? | [README](../README.md) |
| `compare_stages.py` | Motion left between consecutive frames, stage against stage | [stabilization.md](../docs/stabilization.md) |
| `drift_eval.py` (default: restitched roll) | Slow drift over a whole shot | [stabilization.md](../docs/stabilization.md) |
| `public_film.py` (public film) | Does flowlock work on another film, with a known true motion? Against vid.stab | [stabilization.md](../docs/stabilization.md) |
| `public_figure.py`, `restored_figure.py` (public film, simulated roll) | Figures of the README | [README](../README.md) |
| `simulated_ct.py`, `score_simulated_ct.py` (open cartoon) | The whole pipeline on a simulated CT roll whose true motion and clean version are known | [simulated_ct.md](../docs/simulated_ct.md) |
| `optical_reference.py` (restitched roll) | What does restoration lose and change, against the optical scan? | [restoration.md](../docs/restoration.md) |
| `bench_raft.py` (PNG frames of the roll) | TV-L1 against RAFT on synthetic pairs with a known motion | [flow_results.md](../docs/flow_results.md) |
| `compare_flows_raft_tvl1.py` (restitched roll) | RAFT or TV-L1 on the stabilized frames, before restoration | [restoration.md](../docs/restoration.md) |

`bench_synthetic.py`, `eval_confidence.py`, `confidence_real_check.py`, `validate_flow_vs_ncc.py` and
`compare_motion_ct_optical.py` read small extracts of the frame stack (`data/sample/*.npy`,
`data/frames/frames_half_uint16.npy`) that were made by hand and are not produced by any script here.
