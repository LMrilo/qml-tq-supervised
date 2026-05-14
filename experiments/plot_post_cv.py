"""Generate post-CV figures for Config A: learning curve and effective dimension.

Reads results/vqc_4q_angle_hea.json.
Writes:
    results/figures/fig_learning_curve.{pdf,png}
    results/figures/fig_effective_dim.{pdf,png}

Usage::

    python experiments/plot_post_cv.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).parent.parent
RESULTS_FILE = REPO_ROOT / "results" / "vqc_4q_angle_hea.json"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

# SVM CV mean AUC from the architecture study (results/tables/summary.md)
SVM_CV_AUC = 0.9935


def _set_style() -> None:
    sns.set_theme(style="whitegrid", palette="tab10", font_scale=1.1)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    print(f"  → results/figures/{stem}.{{pdf,png}}")


def plot_learning_curve(lc: dict) -> None:
    _set_style()
    train_sizes = np.array(lc["train_sizes_abs"])
    val_mean = np.array(lc["val_mean"])
    val_std = np.array(lc["val_std"])
    train_mean = np.array(lc["train_mean"])
    train_std = np.array(lc["train_std"])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    color_val = sns.color_palette("tab10")[0]
    color_train = sns.color_palette("tab10")[1]

    # Validation curve
    ax.plot(train_sizes, val_mean, "o-", color=color_val, label="Validation AUC", linewidth=2)
    ax.fill_between(
        train_sizes,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.20,
        color=color_val,
    )

    # Training curve
    ax.plot(train_sizes, train_mean, "s--", color=color_train, label="Training AUC",
            linewidth=1.5, alpha=0.8)
    ax.fill_between(
        train_sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.12,
        color=color_train,
    )

    # SVM reference line
    ax.axhline(
        SVM_CV_AUC,
        color="grey",
        linestyle=":",
        linewidth=1.5,
        label=f"SVM CV mean ({SVM_CV_AUC:.4f})",
    )

    ax.set_xlabel("Training set size (samples)")
    ax.set_ylabel("AUC-ROC")
    ax.set_title("Config A (4Q Angle HEA L=1) — Learning Curve")
    ax.set_ylim(0.5, 1.02)
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save_fig(fig, "fig_learning_curve")
    plt.close(fig)


def plot_effective_dim(ed: dict) -> None:
    _set_style()
    n_samples = np.array(ed["n_samples"])
    eff_dims = np.array(ed["effective_dims"])
    n_params = int(ed["n_params"])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    color = sns.color_palette("tab10")[0]

    ax.semilogx(n_samples, eff_dims, "o-", color=color, linewidth=2, markersize=7,
                label="Effective dimension $d_{\\mathrm{eff}}(n)$")

    # Theoretical maximum = n_params
    ax.axhline(
        n_params,
        color="grey",
        linestyle="--",
        linewidth=1.5,
        label=f"$n_{{params}}$ = {n_params} (theoretical max)",
    )

    ax.set_xlabel("Training set size $n$")
    ax.set_ylabel("Effective dimension")
    ax.set_title("Config A (4Q Angle HEA L=1) — Effective Dimension")
    ax.set_ylim(0, n_params * 1.3)
    ax.legend()
    fig.tight_layout()
    _save_fig(fig, "fig_effective_dim")
    plt.close(fig)


def main() -> None:
    with open(RESULTS_FILE) as f:
        data = json.load(f)

    lc = data.get("learning_curve")
    ed = data.get("effective_dim")

    if lc is None:
        print("ERROR: learning_curve missing from JSON.", file=sys.stderr)
        sys.exit(1)
    if ed is None:
        print("ERROR: effective_dim missing from JSON.", file=sys.stderr)
        sys.exit(1)

    print("Plotting learning curve...")
    plot_learning_curve(lc)

    print("Plotting effective dimension...")
    plot_effective_dim(ed)

    print("Done.")


if __name__ == "__main__":
    main()
