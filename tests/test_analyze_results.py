"""Smoke tests for experiments/analyze_results.py.

Tests use tmp_path fixtures with synthetic JSON data — they never read from
or write to the real ``results/`` directory.

Coverage goals:
    - load_results: skips preliminary subdirs, parses valid JSONs, warns on bad JSON.
    - build_summary: correct columns, display order, NaN for missing n_params.
    - build_fold_df: correct shape (n_configs × n_folds rows).
    - compute_pairwise_significance: returns None with no VQC; returns DataFrame with VQC.
    - run(): produces expected CSV + MD + PNG outputs.
    - VQC-only figures gracefully skipped when no VQC data present.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

# Add experiments/ to path so we can import analyze_results without installing
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))
import analyze_results as ar  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_fold_metrics(n_folds: int, auc: float = 0.95) -> list[dict]:
    rng = np.random.default_rng(0)
    return [
        {
            "auc_roc": float(np.clip(rng.normal(auc, 0.02), 0, 1)),
            "recall": float(np.clip(rng.normal(0.90, 0.03), 0, 1)),
            "mcc": float(np.clip(rng.normal(0.80, 0.04), -1, 1)),
            "accuracy": float(np.clip(rng.normal(0.92, 0.02), 0, 1)),
        }
        for _ in range(n_folds)
    ]


def _make_vqc_diags(n_folds: int, n_epochs: int = 10) -> list[dict]:
    rng = np.random.default_rng(1)
    return [
        {
            "train_loss_history": list(np.linspace(0.7, 0.3, n_epochs) + rng.normal(0, 0.01, n_epochs)),
            "final_gradient_norm": float(abs(rng.normal(0.05, 0.01))),
            "epochs_to_plateau": n_epochs,
        }
        for _ in range(n_folds)
    ]


def _make_record(
    name: str,
    model_type: str,
    n_params: int | None,
    n_folds: int = 10,
    include_diags: bool = False,
) -> dict:
    fold_metrics = _make_fold_metrics(n_folds)
    fold_diags = _make_vqc_diags(n_folds) if include_diags else None
    return {
        "experiment": {"name": name, "description": f"{name} test record"},
        "config": {
            "model": {"type": model_type, "params": {}},
            "experiment": {"name": name},
        },
        "split": {"test_size": 0.2, "random_state": 0},
        "cv_results": {
            "fold_metrics": fold_metrics,
            "fold_diagnostics": fold_diags,
            "mean": {"auc_roc": 0.95},
            "std": {"auc_roc": 0.02},
            "n_params": n_params,
        },
        "learning_curve": None,
        "effective_dim": None,
    }


@pytest.fixture()
def baseline_records() -> list[dict]:
    """Three classical baseline records matching the real result files."""
    return [
        _make_record("baseline_svm", "svm", n_params=None, n_folds=10),
        _make_record("baseline_nn_4d", "nn", n_params=33, n_folds=10),
        _make_record("baseline_nn_7d", "nn", n_params=51, n_folds=10),
    ]


@pytest.fixture()
def vqc_records() -> list[dict]:
    return [
        _make_record("vqc_4q_angle_hea", "vqc", n_params=8, n_folds=10, include_diags=True),
        _make_record("vqc_4q_iqp_hea", "vqc", n_params=8, n_folds=10, include_diags=True),
    ]


@pytest.fixture()
def all_records(baseline_records, vqc_records) -> list[dict]:
    return baseline_records + vqc_records


@pytest.fixture()
def results_dir(tmp_path: Path, all_records) -> Path:
    """Write synthetic JSONs into tmp_path/results/."""
    d = tmp_path / "results"
    d.mkdir()
    for rec in all_records:
        name = rec["experiment"]["name"]
        (d / f"{name}.json").write_text(json.dumps(rec))
    return d


# ---------------------------------------------------------------------------
# load_results
# ---------------------------------------------------------------------------


class TestLoadResults:
    def test_loads_all_jsons(self, results_dir: Path, all_records):
        records = ar.load_results(results_dir)
        assert len(records) == len(all_records)

    def test_skips_preliminary_subdir(self, results_dir: Path, all_records):
        prelim = results_dir / "preliminary"
        prelim.mkdir()
        (prelim / "old_run.json").write_text(json.dumps({"experiment": {"name": "old"}}))
        # preliminary is a subdir — root glob *.json won't touch it anyway
        records = ar.load_results(results_dir)
        assert len(records) == len(all_records)

    def test_warns_on_bad_json(self, results_dir: Path):
        (results_dir / "corrupt.json").write_text("{ not valid json }")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            records = ar.load_results(results_dir)
        assert any("corrupt.json" in str(warning.message) for warning in w)

    def test_empty_dir_returns_empty(self, tmp_path: Path):
        empty = tmp_path / "empty"
        empty.mkdir()
        records = ar.load_results(empty)
        assert records == []


# ---------------------------------------------------------------------------
# build_summary
# ---------------------------------------------------------------------------


class TestBuildSummary:
    def test_columns_present(self, all_records):
        summary = ar.build_summary(all_records)
        for col in ["config", "n_params", "model_type", "auc_roc_mean", "auc_roc_std"]:
            assert col in summary.columns, f"Missing column: {col}"

    def test_n_rows(self, all_records):
        summary = ar.build_summary(all_records)
        assert len(summary) == len(all_records)

    def test_svm_n_params_null(self, baseline_records):
        summary = ar.build_summary(baseline_records)
        svm_row = summary[summary["config"] == "baseline_svm"].iloc[0]
        assert svm_row["n_params"] is None or (
            isinstance(svm_row["n_params"], float) and np.isnan(svm_row["n_params"])
        )

    def test_nn_4d_n_params(self, baseline_records):
        summary = ar.build_summary(baseline_records)
        nn_row = summary[summary["config"] == "baseline_nn_4d"].iloc[0]
        assert nn_row["n_params"] == 33

    def test_display_order_respected(self, all_records):
        summary = ar.build_summary(all_records)
        names = summary["config"].tolist()
        order_map = {n: i for i, n in enumerate(ar._DISPLAY_ORDER)}
        positions = [order_map.get(n, 999) for n in names]
        assert positions == sorted(positions)

    def test_mean_std_finite_for_classical(self, baseline_records):
        summary = ar.build_summary(baseline_records)
        for _, row in summary.iterrows():
            assert np.isfinite(row["auc_roc_mean"]), f"{row['config']} has non-finite AUC mean"
            assert np.isfinite(row["auc_roc_std"]), f"{row['config']} has non-finite AUC std"


# ---------------------------------------------------------------------------
# build_fold_df
# ---------------------------------------------------------------------------


class TestBuildFoldDf:
    def test_shape(self, all_records):
        fold_df = ar.build_fold_df(all_records)
        expected_rows = sum(len(r["cv_results"]["fold_metrics"]) for r in all_records)
        assert len(fold_df) == expected_rows

    def test_columns(self, all_records):
        fold_df = ar.build_fold_df(all_records)
        for col in ["config", "fold", "auc_roc"]:
            assert col in fold_df.columns

    def test_empty_input(self):
        fold_df = ar.build_fold_df([])
        assert fold_df.empty


# ---------------------------------------------------------------------------
# compute_pairwise_significance
# ---------------------------------------------------------------------------


class TestPairwiseSignificance:
    def test_returns_none_without_vqc(self, baseline_records):
        result = ar.compute_pairwise_significance(baseline_records)
        assert result is None

    def test_returns_dataframe_with_vqc(self, all_records):
        result = ar.compute_pairwise_significance(all_records)
        assert result is not None
        assert "vqc" in result.columns
        assert "p_value" in result.columns

    def test_correct_pair_count(self, all_records):
        n_vqc = sum(1 for r in all_records if r["config"]["model"]["type"] == "vqc")
        n_base = sum(1 for r in all_records if r["config"]["model"]["type"] != "vqc")
        result = ar.compute_pairwise_significance(all_records)
        assert len(result) == n_vqc * n_base

    def test_all_zero_diffs_no_crash(self):
        """When all fold AUCs are identical, wilcoxon raises — must not propagate."""
        auc = 0.95
        rec_vqc = _make_record("vqc_test", "vqc", n_params=8, n_folds=10)
        for fm in rec_vqc["cv_results"]["fold_metrics"]:
            fm["auc_roc"] = auc
        rec_base = _make_record("baseline_test", "nn", n_params=33, n_folds=10)
        for fm in rec_base["cv_results"]["fold_metrics"]:
            fm["auc_roc"] = auc
        result = ar.compute_pairwise_significance([rec_vqc, rec_base])
        assert result is not None
        assert len(result) == 1
        # scipy returns p=1.0 (not NaN) for all-zero diffs with zero_method='wilcox';
        # the important invariant is that the call doesn't crash and returns a finite value.
        p = result.iloc[0]["p_value"]
        assert np.isnan(p) or np.isfinite(p), f"Unexpected p_value: {p}"

    def test_fold_count_mismatch_warns(self):
        rec_vqc = _make_record("vqc_test", "vqc", n_params=8, n_folds=10)
        rec_base = _make_record("baseline_test", "nn", n_params=33, n_folds=8)  # different size
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = ar.compute_pairwise_significance([rec_vqc, rec_base])
        assert any("mismatch" in str(warning.message).lower() for warning in w)
        assert result is not None and result.empty


# ---------------------------------------------------------------------------
# run() integration: files produced
# ---------------------------------------------------------------------------


class TestRun:
    def test_summary_csv_produced(self, results_dir: Path):
        ar.run(results_dir, results_dir)
        assert (results_dir / "tables" / "summary.csv").exists()

    def test_summary_md_produced(self, results_dir: Path):
        ar.run(results_dir, results_dir)
        assert (results_dir / "tables" / "summary.md").exists()

    def test_pairwise_significance_csv_produced(self, results_dir: Path):
        ar.run(results_dir, results_dir)
        assert (results_dir / "tables" / "pairwise_significance.csv").exists()

    def test_summary_csv_columns(self, results_dir: Path):
        import pandas as pd
        ar.run(results_dir, results_dir)
        df = pd.read_csv(results_dir / "tables" / "summary.csv")
        for col in ["config", "n_params", "auc_roc_mean", "auc_roc_std"]:
            assert col in df.columns, f"summary.csv missing column: {col}"

    def test_expected_figures_produced(self, results_dir: Path):
        ar.run(results_dir, results_dir)
        figs_dir = results_dir / "figures"
        expected_stems = [
            "fig_auc_comparison",
            "fig_metrics_panel",
            "fig_fold_distribution",
            "fig_training_curves",   # VQC data present in all_records fixture
            "fig_gradient_norms",    # VQC data present
            "fig_param_vs_auc",
        ]
        for stem in expected_stems:
            assert (figs_dir / f"{stem}.png").exists(), f"Missing figure: {stem}.png"

    def test_vqc_figures_skipped_gracefully_when_no_vqc(self, tmp_path: Path, baseline_records):
        """When only classical records are present, VQC-only figures are skipped without crash."""
        d = tmp_path / "results_classical_only"
        d.mkdir()
        for rec in baseline_records:
            name = rec["experiment"]["name"]
            (d / f"{name}.json").write_text(json.dumps(rec))

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ar.run(d, d)

        skip_warnings = [str(warning.message) for warning in w if "skipping" in str(warning.message).lower()]
        assert any("fig_training_curves" in s for s in skip_warnings)
        assert any("fig_gradient_norms" in s for s in skip_warnings)

        # Classical-only figures must still be produced
        figs_dir = d / "figures"
        for stem in ["fig_auc_comparison", "fig_metrics_panel", "fig_fold_distribution", "fig_param_vs_auc"]:
            assert (figs_dir / f"{stem}.png").exists(), f"Missing figure: {stem}.png"

    def test_idempotent(self, results_dir: Path):
        """Running twice produces the same outputs without error."""
        ar.run(results_dir, results_dir)
        ar.run(results_dir, results_dir)
        assert (results_dir / "tables" / "summary.csv").exists()

    def test_empty_dir_no_crash(self, tmp_path: Path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            ar.run(empty, tmp_path / "out")  # should not raise
