"""Render model validation metrics from saved experiment records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--training", action="append", default=[], help="label=training.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.comparison.read_text())
    if data.get("complete") is not True:
        raise ValueError("prediction comparison is incomplete")
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.facecolor": "white"})
    rows = data["results"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    x = np.arange(len(rows))
    for axis, metric, title in zip(axes, ["visual_mse", "moving_patch_mse"],
                                   ["All visual patches", "Moving top-32 patches"]):
        for step, offset, color in [(1, -.18, "#397e96"), (2, .18, "#dc9259")]:
            values = [row["metrics"]["true"][f"step{step}_{metric}"] for row in rows]
            bars = axis.bar(x+offset, values, .34, label=f"Step {step}", color=color)
            axis.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
        axis.set(xticks=x, xticklabels=[row["label"] for row in rows], ylabel="Validation MSE (lower is better)", title=title)
        axis.margins(y=.3)
        axis.legend(frameon=False)
    fig.suptitle(f"Same {data['validation_windows']} validation windows; not control success", fontsize=12)
    fig.savefig(args.out / "prediction-errors.png", dpi=180)
    plt.close(fig)
    if not args.training:
        return
    fig, axes = plt.subplots(len(args.training), 2, figsize=(11, 3.6*len(args.training)), squeeze=False, constrained_layout=True)
    for pair, spec in zip(axes, args.training):
        label, path = spec.split("=", 1)
        training = json.loads(Path(path).read_text())
        if training.get("complete") is not True:
            raise ValueError("training is incomplete")
        logs, metadata = training["epochs"], training["metadata"]
        updates = metadata["config"]["steps_per_epoch"]
        selected = metadata["selected_epoch"]
        for axis, metric, title in zip(pair, ["visual_mse", "moving_patch_mse"],
                                       ["All visual patches", "Moving top-32 patches"]):
            for step, color in [(1, "#397e96"), (2, "#dc9259")]:
                values = [log["validation"][f"step{step}_{metric}"] for log in logs]
                axis.plot([log["epoch"]*updates for log in logs], values, marker=".", color=color, label=f"Step {step}")
            axis.axvline(selected*updates, linestyle="--", color="#7b8995", label="Selected checkpoint")
            axis.set(title=f"{label}: {title}", xlabel="Optimizer updates within this stage", ylabel="Validation MSE")
            axis.legend(frameon=False, fontsize=8)
    fig.savefig(args.out / "learning-curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
