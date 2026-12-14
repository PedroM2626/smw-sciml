"""Regenerate the paper's held-out transfer table and its comparative figure."""

import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "mlp": "MLP",
    "soft_pinn": "Soft PINN",
    "hard_pinn": "Hard residual PINN",
    "deeponet": "DeepONet",
    "physics_constrained_deeponet": "Constrained DeepONet",
    "fno": "FNO",
    "invariant": "Invariant PINN",
    "lstm": "LSTM",
    "analytical": "Analytical",
}


def read(name):
    return json.loads((ROOT / "results" / (name + "_metrics.json")).read_text(encoding="utf8"))


def transfer_rows(data):
    for key, row in data["models"].items():
        d = row["domains"]
        drift = " | ".join(
            f"{d[tag]['drift']['120']['mean_px']:.1f}"
            for tag in ("t29_air", "t27_air", "t26_water")
        )
        yield f"| {NAMES[key]} | {row['parameters']:,} | {row['cpu_us_per_row']:.2f} | {drift} |"


def render(data, speeds, path):
    keys = list(data["models"])
    labels = [NAMES[k] for k in keys]
    navy = "#15394c"
    teal = "#087f75"
    orange = "#c9612d"
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.2), sharey=True)
    fig.subplots_adjust(left=0.195, right=0.976, top=0.73, bottom=0.19, wspace=0.18)
    fig.text(0.025, 0.91, "How dynamics models transfer", size=19, weight="bold", color=navy)
    fig.text(
        0.026,
        0.84,
        "Lower is better in each panel. Points share rows across tasks. The analytical model has no fitted speed arm.",
        color=navy,
        size=10,
    )
    for ax, (title, color) in zip(
        axes,
        [("Unseen speed", navy), ("Terrestrial stage 0x27", teal), ("Water in stage 0x26", orange)],
    ):
        ax.set_title(title, loc="left", size=11, weight="bold", color=color, pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.21)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, pad=6)
    axes[0].set_yticks(range(len(keys)), labels)
    axes[0].invert_yaxis()
    for i, k in enumerate(keys):
        cells = [r["unseen"]["vx_mae"] for r in speeds["runs"] if r["model"] == k]
        domains = data["models"][k]["domains"]
        values = [mean(cells) if cells else None] + [
            domains[tag]["drift"]["120"]["mean_px"] for tag in ("t27_air", "t26_water")
        ]
        for ax, val, color in zip(axes, values, [navy, teal, orange]):
            if val is None:
                continue
            ax.hlines(i, 0, val, color=color, alpha=0.28, linewidth=2)
            ax.scatter(val, i, s=35, color=color, zorder=3)
            ax.annotate(
                f"{val:.1f}",
                (val, i),
                xytext=(6, -3),
                textcoords="offset points",
                fontsize=8,
                color=color,
            )
    for i, ax in enumerate(axes):
        ax.set_xlim(0, ax.get_xlim()[1] * 1.19)
        ax.set_xlabel(
            "Velocity MAE (subpixels/frame)" if i == 0 else "120-step drift (px)",
            fontsize=9,
            labelpad=9,
        )
    fig.text(
        0.025,
        0.035,
        "Speed study   /   3 fresh fits per architecture       •       Drift study   /   64 overlapping starts per domain, frozen weights",
        size=9,
        color=navy,
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    data = read("regime_transfer")
    print("\n".join(transfer_rows(data)))
    render(data, read("speed_transfer"), ROOT / "results/figures/transfer_comparison.png")
