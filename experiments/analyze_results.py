"""Results-analysis pipeline for the QML architecture study.

Loads all experiment JSON files from ``--input-dir`` (skipping ``preliminary/``
and ``preliminary_v2/`` subdirectories), extracts per-fold metrics and VQC
training diagnostics, and writes tables + figures to ``--output-dir``.

Outputs
-------
Tables (CSV + Markdown):
    summary.csv / summary.md
        One row per config: name, n_params, mean±std AUC/recall/MCC/accuracy.
    pairwise_significance.csv
        Wilcoxon signed-rank p-values for each VQC vs each classical baseline
        on fold-level AUC (requires matched 150-fold structure).

Figures (PDF + PNG, 300 DPI):
    fig_auc_comparison      — Bar chart of mean AUC ± std across configs.
    fig_metrics_panel       — 2×2 panel: AUC, recall, MCC, accuracy.
    fig_fold_distribution   — Violin + strip plot of per-fold AUC.
    fig_training_curves     — VQC only: mean ± std training loss over epochs.
    fig_gradient_norms      — VQC only: per-fold final gradient norm by config.
    fig_param_vs_auc        — Scatter: n_params vs mean AUC (SVM excluded).

Usage
-----
    python experiments/analyze_results.py
    python experiments/analyze_results.py --input-dir results --output-dir results
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import wilcoxon

matplotlib.use("Agg")  # non-interactive backend; never calls plt.show()

# ---------------------------------------------------------------------------
# Display order (configs listed first are shown left/first in all plots)
# ---------------------------------------------------------------------------
_DISPLAY_ORDER = [
    "vqc_4q_angle_hea",
    "vqc_4q_iqp_hea",
    "vqc_7q_angle_hea",
    "vqc_4q_angle_sel",
    "baseline_svm",
    "baseline_nn_4d",
    "baseline_nn_7d",
]

_PALETTE = "tab10"
_METRICS = ["auc_roc", "recall", "mcc", "accuracy"]
_METRIC_LABELS = {
    "auc_roc": "AUC-ROC",
    "recall": "Recall (malignant)",
    "mcc": "MCC",
    "accuracy": "Accuracy",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_results(input_dir: Path) -> list[dict[str, Any]]:
    """Load all experiment JSONs from ``input_dir``, skipping ``preliminary*`` subdirs.

    Args:
        input_dir: Directory to search (non-recursive at the top level only;
            subdirectories named ``preliminary`` or ``preliminary_v2`` are skipped).

    Returns:
        List of parsed JSON dicts, one per experiment file found.
    """
    skip = {"preliminary", "preliminary_v2"}
    records: list[dict[str, Any]] = []
    for p in sorted(input_dir.glob("*.json")):
        # Skip files inside excluded subdirectories (they shouldn't match *.json at
        # root level, but guard anyway).
        if any(part in skip for part in p.parts):
            continue
        if p.name == "final_test_holdout.json":
            continue
        try:
            with p.open() as f:
                records.append(json.load(f))
        except (json.JSONDecodeError, OSError) as exc:
            warnings.warn(f"Skipping {p}: {exc}", UserWarning, stacklevel=2)
    return records


def _extract_config_name(record: dict[str, Any]) -> str:
    return record["experiment"]["name"]


def _extract_n_params(record: dict[str, Any]) -> int | None:
    return record["cv_results"].get("n_params")


def _extract_fold_metrics(record: dict[str, Any]) -> pd.DataFrame:
    """Return a DataFrame with one row per fold, columns = metric names."""
    rows = record["cv_results"]["fold_metrics"]
    return pd.DataFrame(rows)


def _extract_fold_diagnostics(record: dict[str, Any]) -> list[dict] | None:
    """Return fold_diagnostics list, or None if classical model."""
    return record["cv_results"].get("fold_diagnostics")


def build_summary(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the per-config summary DataFrame.

    Args:
        records: Loaded JSON records.

    Returns:
        DataFrame with columns:
        ``config``, ``n_params``, ``model_type``,
        and ``{metric}_mean`` / ``{metric}_std`` for each metric.
    """
    rows = []
    for rec in records:
        name = _extract_config_name(rec)
        n_params = _extract_n_params(rec)
        model_type = rec["config"]["model"]["type"]
        fm = _extract_fold_metrics(rec)
        row: dict[str, Any] = {"config": name, "n_params": n_params, "model_type": model_type}
        for metric in _METRICS:
            if metric in fm.columns:
                vals = fm[metric].dropna()
                row[f"{metric}_mean"] = float(vals.mean()) if len(vals) > 0 else float("nan")
                row[f"{metric}_std"] = float(vals.std(ddof=0)) if len(vals) > 0 else float("nan")
        rows.append(row)

    df = pd.DataFrame(rows)
    # Sort by display order; configs not in _DISPLAY_ORDER go at the end
    order_map = {name: i for i, name in enumerate(_DISPLAY_ORDER)}
    df["_order"] = df["config"].map(lambda c: order_map.get(c, len(_DISPLAY_ORDER)))
    df = df.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    return df


def build_fold_df(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a long-form DataFrame with one row per (config, fold, metric).

    Args:
        records: Loaded JSON records.

    Returns:
        DataFrame with columns ``config``, ``fold``, and one column per metric.
    """
    frames = []
    for rec in records:
        name = _extract_config_name(rec)
        fm = _extract_fold_metrics(rec)
        fm.insert(0, "config", name)
        fm.insert(1, "fold", range(len(fm)))
        frames.append(fm)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    order_map = {name: i for i, name in enumerate(_DISPLAY_ORDER)}
    df["_order"] = df["config"].map(lambda c: order_map.get(c, len(_DISPLAY_ORDER)))
    df = df.sort_values(["_order", "fold"]).drop(columns="_order").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Pairwise significance
# ---------------------------------------------------------------------------


def compute_pairwise_significance(records: list[dict[str, Any]]) -> pd.DataFrame | None:
    """Wilcoxon signed-rank test for each VQC vs each classical baseline on AUC.

    Requires that all configs share the same 150-fold structure (matched folds).
    Returns ``None`` if no VQC configs are present.

    Args:
        records: Loaded JSON records.

    Returns:
        DataFrame with columns ``vqc``, ``baseline``, ``statistic``, ``p_value``,
        or ``None`` if no VQC configs found.
    """
    vqc_records = [r for r in records if r["config"]["model"]["type"] == "vqc"]
    baseline_records = [r for r in records if r["config"]["model"]["type"] != "vqc"]

    if not vqc_records:
        return None

    rows = []
    for vr in vqc_records:
        vqc_name = _extract_config_name(vr)
        vqc_aucs = _extract_fold_metrics(vr)["auc_roc"].values
        for br in baseline_records:
            base_name = _extract_config_name(br)
            base_aucs = _extract_fold_metrics(br)["auc_roc"].values
            if len(vqc_aucs) != len(base_aucs):
                warnings.warn(
                    f"Fold count mismatch: {vqc_name} ({len(vqc_aucs)}) vs "
                    f"{base_name} ({len(base_aucs)}). Skipping pair.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            diffs = vqc_aucs - base_aucs
            try:
                stat, p_val = wilcoxon(
                    diffs,
                    zero_method="wilcox",
                    alternative="two-sided",
                )
            except ValueError:
                # All differences are zero — cannot compute test statistic.
                stat, p_val = float("nan"), float("nan")
            rows.append(
                {
                    "vqc": vqc_name,
                    "baseline": base_name,
                    "statistic": float(stat),
                    "p_value": float(p_val),
                }
            )

    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------


def _set_style() -> None:
    sns.set_theme(style="whitegrid", palette=_PALETTE, font_scale=1.1)


def _save_fig(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    for ext in ("pdf", "png"):
        path = output_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Individual figures
# ---------------------------------------------------------------------------


def fig_auc_comparison(summary: pd.DataFrame, output_dir: Path) -> None:
    """Bar chart of mean AUC ± std for each configuration."""
    _set_style()
    fig, ax = plt.subplots(figsize=(9, 4))

    configs = summary["config"].tolist()
    means = summary["auc_roc_mean"].tolist()
    stds = summary["auc_roc_std"].tolist()
    x = np.arange(len(configs))

    palette = sns.color_palette(_PALETTE, len(configs))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=palette, edgecolor="white", width=0.65)
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Mean AUC-ROC")
    ax.set_ylim(max(0, min(means) - 0.08), 1.02)
    ax.set_title("AUC-ROC by Configuration (mean ± population std, 150 folds)")

    # Annotate each bar with its mean value
    for bar, mean in zip(bars, means):
        if not np.isnan(mean):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(stds) * 0.15,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    _save_fig(fig, output_dir, "fig_auc_comparison")


def fig_metrics_panel(summary: pd.DataFrame, output_dir: Path) -> None:
    """2×2 panel of bar charts for AUC, recall, MCC, accuracy."""
    _set_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    configs = summary["config"].tolist()
    x = np.arange(len(configs))
    palette = sns.color_palette(_PALETTE, len(configs))

    for ax, metric in zip(axes.flat, _METRICS):
        col_mean = f"{metric}_mean"
        col_std = f"{metric}_std"
        if col_mean not in summary.columns:
            ax.set_visible(False)
            continue
        means = summary[col_mean].tolist()
        stds = summary[col_std].tolist()
        ax.bar(x, means, yerr=stds, capsize=3, color=palette, edgecolor="white", width=0.65)
        ax.set_xticks(x)
        ax.set_xticklabels(configs, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(_METRIC_LABELS[metric])
        ax.set_title(_METRIC_LABELS[metric])
        low = min((v for v in means if not np.isnan(v)), default=0)
        ax.set_ylim(max(-0.1, low - 0.12), 1.05 if metric != "mcc" else 1.05)

    fig.suptitle("All Metrics by Configuration (mean ± std, 150 folds)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig_metrics_panel")


def fig_fold_distribution(fold_df: pd.DataFrame, output_dir: Path) -> None:
    """Violin + strip plot of per-fold AUC distribution for each configuration."""
    _set_style()
    if fold_df.empty or "auc_roc" not in fold_df.columns:
        warnings.warn("No fold data for fig_fold_distribution; skipping.", UserWarning, stacklevel=2)
        return

    configs_present = fold_df["config"].unique().tolist()
    order_map = {name: i for i, name in enumerate(_DISPLAY_ORDER)}
    configs_ordered = sorted(configs_present, key=lambda c: order_map.get(c, len(_DISPLAY_ORDER)))

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.violinplot(
        data=fold_df,
        x="config",
        y="auc_roc",
        hue="config",
        order=configs_ordered,
        inner=None,
        palette=_PALETTE,
        linewidth=0.8,
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=fold_df,
        x="config",
        y="auc_roc",
        order=configs_ordered,
        color="black",
        alpha=0.15,
        size=2.5,
        jitter=True,
        ax=ax,
    )
    ax.set_xticks(range(len(configs_ordered)))
    ax.set_xticklabels(configs_ordered, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("AUC-ROC")
    ax.set_xlabel("")
    ax.set_title("Per-Fold AUC-ROC Distribution (150 folds per configuration)")
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig_fold_distribution")


def fig_training_curves(records: list[dict[str, Any]], output_dir: Path) -> None:
    """VQC mean ± std training loss over epochs.

    Skipped with a warning if no VQC records with fold_diagnostics are present.
    """
    vqc_records = [
        r for r in records
        if r["config"]["model"]["type"] == "vqc"
        and r["cv_results"].get("fold_diagnostics") is not None
    ]
    if not vqc_records:
        warnings.warn(
            "No VQC fold_diagnostics found; skipping fig_training_curves.",
            UserWarning,
            stacklevel=2,
        )
        return

    _set_style()
    fig, ax = plt.subplots(figsize=(9, 5))
    palette = sns.color_palette(_PALETTE, len(vqc_records))

    for rec, color in zip(vqc_records, palette):
        name = _extract_config_name(rec)
        diags = rec["cv_results"]["fold_diagnostics"]
        histories = [d["train_loss_history"] for d in diags if d and d.get("train_loss_history")]
        if not histories:
            continue
        max_len = max(len(h) for h in histories)
        # Pad shorter histories with NaN (early stops or partial runs)
        mat = np.full((len(histories), max_len), np.nan)
        for i, h in enumerate(histories):
            mat[i, : len(h)] = h
        mean_loss = np.nanmean(mat, axis=0)
        std_loss = np.nanstd(mat, axis=0)
        epochs = np.arange(1, max_len + 1)
        ax.plot(epochs, mean_loss, label=name, color=color, linewidth=1.5)
        ax.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss, alpha=0.15, color=color)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss (BCE)")
    ax.set_title("VQC Training Curves (mean ± std over 150 folds)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig_training_curves")


def fig_gradient_norms(records: list[dict[str, Any]], output_dir: Path) -> None:
    """VQC per-fold final gradient norm distribution by configuration.

    Skipped with a warning if no VQC records with fold_diagnostics are present.
    """
    vqc_records = [
        r for r in records
        if r["config"]["model"]["type"] == "vqc"
        and r["cv_results"].get("fold_diagnostics") is not None
    ]
    if not vqc_records:
        warnings.warn(
            "No VQC fold_diagnostics found; skipping fig_gradient_norms.",
            UserWarning,
            stacklevel=2,
        )
        return

    _set_style()
    rows = []
    for rec in vqc_records:
        name = _extract_config_name(rec)
        diags = rec["cv_results"]["fold_diagnostics"]
        for d in diags:
            if d and d.get("final_gradient_norm") is not None:
                rows.append({"config": name, "grad_norm": float(d["final_gradient_norm"])})

    if not rows:
        warnings.warn("No gradient norm data; skipping fig_gradient_norms.", UserWarning, stacklevel=2)
        return

    df = pd.DataFrame(rows)
    order_map = {name: i for i, name in enumerate(_DISPLAY_ORDER)}
    configs_ordered = sorted(
        df["config"].unique().tolist(),
        key=lambda c: order_map.get(c, len(_DISPLAY_ORDER)),
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.violinplot(
        data=df,
        x="config",
        y="grad_norm",
        hue="config",
        order=configs_ordered,
        inner="box",
        palette=_PALETTE,
        linewidth=0.8,
        legend=False,
        ax=ax,
    )
    ax.set_xticks(range(len(configs_ordered)))
    ax.set_xticklabels(configs_ordered, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Final Gradient Norm")
    ax.set_xlabel("")
    ax.set_title("VQC Final Gradient Norms by Configuration (150 folds)")
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig_gradient_norms")


def fig_param_vs_auc(summary: pd.DataFrame, output_dir: Path) -> None:
    """Scatter: n_params vs mean AUC-ROC (SVM excluded; n_params=None skipped).

    Marker shape distinguishes VQC (circle) from NN (triangle).
    """
    _set_style()
    df = summary.dropna(subset=["n_params", "auc_roc_mean"]).copy()
    df = df[df["n_params"].notna()]

    if df.empty:
        warnings.warn("No configs with finite n_params; skipping fig_param_vs_auc.", UserWarning, stacklevel=2)
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    palette = sns.color_palette(_PALETTE, len(df))

    for (_, row), color in zip(df.iterrows(), palette):
        marker = "o" if row["model_type"] == "vqc" else "^"
        ax.errorbar(
            row["n_params"],
            row["auc_roc_mean"],
            yerr=row["auc_roc_std"],
            fmt=marker,
            color=color,
            markersize=9,
            capsize=4,
            label=row["config"],
        )

    ax.set_xlabel("Number of Parameters")
    ax.set_ylabel("Mean AUC-ROC")
    ax.set_title("Parameter Count vs Mean AUC-ROC\n(● VQC  ▲ NN;  SVM excluded)")
    ax.legend(fontsize=8, loc="lower right", ncol=1)
    low = df["auc_roc_mean"].min()
    ax.set_ylim(max(0, low - 0.06), 1.02)
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig_param_vs_auc")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(input_dir: Path, output_dir: Path) -> None:
    """Load results, produce all tables and figures.

    Args:
        input_dir: Directory containing experiment JSON files.
        output_dir: Directory where tables and figures are written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    records = load_results(input_dir)
    if not records:
        warnings.warn(f"No JSON files found in {input_dir}; nothing to do.", UserWarning, stacklevel=2)
        return

    print(f"Loaded {len(records)} experiment record(s): {[_extract_config_name(r) for r in records]}")

    summary = build_summary(records)
    fold_df = build_fold_df(records)

    # --- Tables ---
    summary.to_csv(tables_dir / "summary.csv", index=False)
    _write_summary_md(summary, tables_dir / "summary.md")

    sig_df = compute_pairwise_significance(records)
    if sig_df is not None:
        sig_df.to_csv(tables_dir / "pairwise_significance.csv", index=False)
    else:
        print("No VQC configs present; pairwise_significance.csv not written.")

    # --- Figures ---
    fig_auc_comparison(summary, figures_dir)
    fig_metrics_panel(summary, figures_dir)
    fig_fold_distribution(fold_df, figures_dir)
    fig_training_curves(records, figures_dir)
    fig_gradient_norms(records, figures_dir)
    fig_param_vs_auc(summary, figures_dir)

    print(f"Tables written to {tables_dir}/")
    print(f"Figures written to {figures_dir}/")


def _write_summary_md(df: pd.DataFrame, path: Path) -> None:
    """Write the summary DataFrame as a Markdown table."""
    lines = []
    col_order = (
        ["config", "n_params"]
        + [f"{m}_mean" for m in _METRICS]
        + [f"{m}_std" for m in _METRICS]
    )
    cols = [c for c in col_order if c in df.columns]
    header = " | ".join(cols)
    sep = " | ".join(["---"] * len(cols))
    lines.append(f"| {header} |")
    lines.append(f"| {sep} |")
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(f"{v:.4f}" if not np.isnan(v) else "—")
            elif v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("—")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing experiment JSON files (default: results/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for tables and figures (default: results/).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(args.input_dir, args.output_dir)
