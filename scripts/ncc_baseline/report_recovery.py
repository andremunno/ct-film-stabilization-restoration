"""Save a small reproducible held-out comparison figure and metrics snapshot."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", default="results/stabilized_ncc_recovery_full/evaluation.json")
    args = parser.parse_args()
    result = json.loads(Path(args.result).read_text())
    rows = [r for r in result["pairs"] if 130 <= r["pair"] < 199 and "baseline_px" in r]
    differences = np.array([r["nonrigid_px"] - r["baseline_px"] for r in rows])
    result["held_out_paired_change"] = {
        "improved_pairs": int((differences < 0).sum()),
        "worsened_over_1px": int((differences > 1).sum()),
        "median_change_px": float(np.median(differences)),
        "largest_increase_px": float(differences.max()),
        "unevaluable_pairs": [
            r["pair"] for r in result["pairs"] if 130 <= r["pair"] < 199 and "baseline_px" not in r
        ],
    }
    Path("docs/ncc_baseline/metrics/recovery.json").write_text(json.dumps(result, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    groups = ["all", "accepted", "rejected"]
    xs = np.arange(3)
    summary = result["splits"]["held_out"]
    axes[0].bar(
        xs - 0.18,
        [summary[g]["baseline_px"] for g in groups],
        0.36,
        label="Previous non-rigid",
        color="#64748b",
    )
    axes[0].bar(
        xs + 0.18,
        [summary[g]["nonrigid_px"] for g in groups],
        0.36,
        label="With pair recovery",
        color="#0d9488",
    )
    axes[0].set_xticks(xs, ["All", "Affine accepted", "Affine rejected"])
    axes[0].set_ylabel("Median patch motion (pixels)")
    axes[0].set_title("Held-out frames 130–199, common anchors")
    axes[0].legend()
    for accepted, label, color in [
        (True, "Affine accepted", "#64748b"),
        (False, "Affine rejected", "#0d9488"),
    ]:
        selected = [r for r in rows if r["affine_accepted"] == accepted]
        axes[1].scatter(
            [r["baseline_px"] for r in selected],
            [r["nonrigid_px"] for r in selected],
            label=label,
            color=color,
            s=24,
        )
    bound = max(max(r["baseline_px"], r["nonrigid_px"]) for r in rows) * 1.05
    axes[1].plot([0, bound], [0, bound], "--", color="#999999", lw=1)
    axes[1].set(
        xlabel="Previous non-rigid (pixels)",
        ylabel="With pair recovery (pixels)",
        title="Each dot is one pair; below line is lower motion",
    )
    axes[1].legend()
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig("docs/ncc_baseline/figures/recovery_comparison.png", dpi=160)
    plt.close(fig)
    print(json.dumps({"held_out": summary, "paired_change": result["held_out_paired_change"]}, indent=2))


if __name__ == "__main__":
    main()
