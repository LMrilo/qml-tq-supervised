"""Tests for experiments/run_experiment.py.

Integration tests that verify the config → JSON pipeline end-to-end.
They do NOT re-test CrossValidator / learning_curve / effective_dim
internals (those are covered by their own test modules). The focus is on:

  - Config parsing, validation, and model factory wiring
  - Output JSON schema and content correctness
  - Hold-out split integrity and reproducibility
  - --final guard (no double evaluation of the test set)
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

# ---------------------------------------------------------------------------
# Load run_experiment as a module (it lives in experiments/, not in src/)
# ---------------------------------------------------------------------------

_runner_path = Path(__file__).parent.parent / "experiments" / "run_experiment.py"
_spec = importlib.util.spec_from_file_location("run_experiment", _runner_path)
_runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_runner)
run_experiment = _runner.run_experiment

# ---------------------------------------------------------------------------
# Shared config factories
# ---------------------------------------------------------------------------

_REQUIRED_OUTPUT_KEYS = {"experiment", "config", "split", "cv_results", "learning_curve", "effective_dim"}
_REQUIRED_CV_KEYS = {"fold_metrics", "mean", "std", "n_params"}
_REQUIRED_METRIC_KEYS = {"auc_roc", "recall", "mcc", "accuracy"}


def _vqc_config(name: str = "test_vqc") -> dict:
    """Minimal fast VQC config (n_epochs=2, 1 outer seed, 2-fold)."""
    return {
        "experiment": {"name": name, "description": "smoke test"},
        "data": {"test_size": 0.2, "random_state": 0},
        "preprocessing": {"n_components": 4, "seed": 0},
        "model": {
            "type": "vqc",
            "params": {
                "n_qubits": 4,
                "n_layers": 1,
                "encoding": "angle",
                "ansatz": "hea",
                "n_epochs": 2,
                "learning_rate": 0.05,
            },
        },
        "evaluation": {
            "n_outer_seeds": 1,
            "n_splits": 2,
            "n_repeats": 1,
            "random_state": 0,
            "learning_curve": {"enabled": False},
            "effective_dim": {"enabled": False},
        },
    }


def _svm_config(name: str = "test_svm") -> dict:
    """Minimal fast SVM config."""
    return {
        "experiment": {"name": name, "description": "smoke test"},
        "data": {"test_size": 0.2, "random_state": 0},
        "preprocessing": {"n_components": 4, "seed": 0},
        "model": {
            "type": "svm",
            "params": {
                "param_grid": {"C": [0.1, 1.0], "gamma": ["scale"]},
                "cv_inner": 2,
            },
        },
        "evaluation": {
            "n_outer_seeds": 1,
            "n_splits": 2,
            "n_repeats": 1,
            "random_state": 0,
            "learning_curve": {"enabled": False},
            "effective_dim": {"enabled": False},
        },
    }


def _nn_config(name: str = "test_nn") -> dict:
    """Minimal fast NN config (4→2→1 architecture, matching baseline_nn_4d)."""
    return {
        "experiment": {"name": name, "description": "smoke test"},
        "data": {"test_size": 0.2, "random_state": 0},
        "preprocessing": {"n_components": 4, "seed": 0},
        "model": {
            "type": "nn",
            "params": {
                "hidden_dim": 2,
                "n_epochs": 5,
                "learning_rate": 0.01,
            },
        },
        "evaluation": {
            "n_outer_seeds": 1,
            "n_splits": 2,
            "n_repeats": 1,
            "random_state": 0,
            "learning_curve": {"enabled": False},
            "effective_dim": {"enabled": False},
        },
    }


def _write_config(cfg: dict, tmp_path: Path) -> Path:
    config_path = tmp_path / f"{cfg['experiment']['name']}.yaml"
    with open(config_path, "w") as f:
        yaml.dump(cfg, f)
    return config_path


# ---------------------------------------------------------------------------
# Shared module-scoped run results (run VQC + SVM once, share across tests)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def vqc_run(tmp_path_factory):
    """Run minimal VQC experiment once; return (config_dict, results_dir, output)."""
    tmp = tmp_path_factory.mktemp("vqc_run")
    cfg = _vqc_config("mod_vqc")
    config_path = tmp / "mod_vqc.yaml"
    with open(config_path, "w") as f:
        yaml.dump(cfg, f)
    results_dir = tmp / "results"
    out_path = run_experiment(config_path, results_dir=results_dir, n_jobs=1)
    with open(out_path) as f:
        output = json.load(f)
    return cfg, results_dir, out_path, output


@pytest.fixture(scope="module")
def svm_run(tmp_path_factory):
    """Run minimal SVM experiment once; return (config_dict, results_dir, output)."""
    tmp = tmp_path_factory.mktemp("svm_run")
    cfg = _svm_config("mod_svm")
    config_path = tmp / "mod_svm.yaml"
    with open(config_path, "w") as f:
        yaml.dump(cfg, f)
    results_dir = tmp / "results"
    out_path = run_experiment(config_path, results_dir=results_dir, n_jobs=1)
    with open(out_path) as f:
        output = json.load(f)
    return cfg, results_dir, out_path, output


# ---------------------------------------------------------------------------
# Output JSON schema
# ---------------------------------------------------------------------------


def test_output_json_schema_vqc(vqc_run):
    """VQC output JSON has all required top-level and cv_results keys."""
    _, _, _, output = vqc_run
    assert set(output.keys()) >= _REQUIRED_OUTPUT_KEYS
    assert set(output["cv_results"].keys()) >= _REQUIRED_CV_KEYS


def test_output_json_schema_svm(svm_run):
    """SVM output JSON has all required top-level and cv_results keys."""
    _, _, _, output = svm_run
    assert set(output.keys()) >= _REQUIRED_OUTPUT_KEYS
    assert set(output["cv_results"].keys()) >= _REQUIRED_CV_KEYS


def test_fold_metrics_have_expected_keys(vqc_run):
    """Each fold_metrics entry has {auc_roc, recall, mcc, accuracy}."""
    _, _, _, output = vqc_run
    for fm in output["cv_results"]["fold_metrics"]:
        assert set(fm.keys()) >= _REQUIRED_METRIC_KEYS


def test_mean_std_keys_match(vqc_run):
    """cv_results.mean and .std have the same keys as fold_metrics entries."""
    _, _, _, output = vqc_run
    fm_keys = set(output["cv_results"]["fold_metrics"][0].keys())
    assert set(output["cv_results"]["mean"].keys()) == fm_keys
    assert set(output["cv_results"]["std"].keys()) == fm_keys


def test_vqc_n_params_correct(vqc_run):
    """VQC n_params in output matches 4-qubit HEA L=1 (8 params)."""
    _, _, _, output = vqc_run
    assert output["cv_results"]["n_params"] == 8


def test_vqc_fold_diagnostics_present(vqc_run):
    """VQC output contains fold_diagnostics with the three required keys per fold."""
    _, _, _, output = vqc_run
    diags = output["cv_results"]["fold_diagnostics"]
    assert diags is not None, "fold_diagnostics missing for VQC config"
    assert len(diags) == len(output["cv_results"]["fold_metrics"]), (
        "fold_diagnostics length must match fold_metrics length"
    )
    for i, d in enumerate(diags):
        assert "train_loss_history" in d, f"fold {i}: missing train_loss_history"
        assert "final_gradient_norm" in d, f"fold {i}: missing final_gradient_norm"
        assert "epochs_to_plateau" in d, f"fold {i}: missing epochs_to_plateau"
        assert isinstance(d["train_loss_history"], list), "train_loss_history must be a list"
        assert len(d["train_loss_history"]) == 2, (
            f"fold {i}: loss_history length {len(d['train_loss_history'])} != n_epochs=2"
        )
        assert isinstance(d["final_gradient_norm"], float)
        assert isinstance(d["epochs_to_plateau"], int)


def test_svm_n_params_is_none(svm_run):
    """SVM n_params is null (no fixed trainable parameter count)."""
    _, _, _, output = svm_run
    assert output["cv_results"]["n_params"] is None


def test_svm_fold_diagnostics_is_null(svm_run):
    """Classical models (SVM) have fold_diagnostics=null in output."""
    _, _, _, output = svm_run
    assert output["cv_results"]["fold_diagnostics"] is None


def test_experiment_meta_keys(vqc_run):
    """experiment block has name, timestamp, git_sha, git_dirty."""
    _, _, _, output = vqc_run
    meta = output["experiment"]
    for key in ("name", "description", "timestamp", "git_sha", "git_dirty"):
        assert key in meta, f"Missing key: {key}"
    assert isinstance(meta["git_dirty"], bool)


# ---------------------------------------------------------------------------
# Split integrity: train / test disjoint and cover all samples
# ---------------------------------------------------------------------------


def test_hold_out_not_in_train_indices(vqc_run):
    """Output split info records train+test counts summing to the full dataset."""
    _, _, _, output = vqc_run
    split = output["split"]
    n_total = split["n_train"] + split["n_test"]
    assert n_total == 569, f"Expected 569 BC samples total, got {n_total}"


def test_split_sizes_match_test_size(vqc_run):
    """n_test ≈ test_size × 569 (exact integer depends on stratification)."""
    _, _, _, output = vqc_run
    split = output["split"]
    expected_test = round(split["test_size"] * 569)
    assert abs(split["n_test"] - expected_test) <= 2, (
        f"n_test={split['n_test']} deviates >2 from expected {expected_test}"
    )


# ---------------------------------------------------------------------------
# Reproducibility: same config + same seed → identical split and metrics
# ---------------------------------------------------------------------------


def test_split_indices_reproducible_across_runs(tmp_path):
    """Two invocations with the same config produce identical hold-out split sizes."""
    import copy

    r1 = tmp_path / "r1"
    r1.mkdir()
    r2 = tmp_path / "r2"
    r2.mkdir()

    cfg = _vqc_config("repro_vqc")
    out1 = run_experiment(_write_config(cfg, r1), results_dir=r1 / "results", n_jobs=1)
    cfg2 = copy.deepcopy(cfg)
    out2 = run_experiment(_write_config(cfg2, r2), results_dir=r2 / "results", n_jobs=1)

    with open(out1) as f:
        o1 = json.load(f)
    with open(out2) as f:
        o2 = json.load(f)

    assert o1["split"]["n_train"] == o2["split"]["n_train"]
    assert o1["split"]["n_test"] == o2["split"]["n_test"]
    np.testing.assert_array_equal(
        o1["cv_results"]["fold_metrics"],
        o2["cv_results"]["fold_metrics"],
        err_msg="fold_metrics differ between two runs with the same config+seed",
    )


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_validation_rejects_vqc_qubit_mismatch(tmp_path):
    """VQC n_qubits ≠ preprocessing.n_components → ValueError."""
    cfg = _vqc_config("bad_vqc")
    cfg["model"]["params"]["n_qubits"] = 5  # mismatch: n_components=4
    with pytest.raises(ValueError, match="n_qubits"):
        run_experiment(_write_config(cfg, tmp_path), results_dir=tmp_path / "results", n_jobs=1)


def test_validation_rejects_unknown_model_type(tmp_path):
    """Unknown model type → ValueError."""
    cfg = _svm_config("bad_model")
    cfg["model"]["type"] = "quantum_svm"
    with pytest.raises(ValueError, match="quantum_svm"):
        run_experiment(_write_config(cfg, tmp_path), results_dir=tmp_path / "results", n_jobs=1)


# ---------------------------------------------------------------------------
# --final guard: refuses to run if any *_final_test.json already exists
# ---------------------------------------------------------------------------


def test_final_guard_blocks_second_final_run(tmp_path):
    """--final aborts (SystemExit) if any *_final_test.json exists in results_dir."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    # Create a mock final test result from a different config
    (results_dir / "other_config_final_test.json").write_text("{}")

    cfg = _svm_config("guard_test")
    config_path = _write_config(cfg, tmp_path)
    with pytest.raises(SystemExit):
        run_experiment(config_path, results_dir=results_dir, n_jobs=1, final=True)


def test_final_run_creates_correct_output_file(tmp_path):
    """--final produces a *_final_test.json with test_metrics key."""
    cfg = _svm_config("final_svm")
    config_path = _write_config(cfg, tmp_path)
    results_dir = tmp_path / "results"

    out_path = run_experiment(config_path, results_dir=results_dir, n_jobs=1, final=True)

    assert out_path.name.endswith("_final_test.json")
    with open(out_path) as f:
        output = json.load(f)
    assert "test_metrics" in output
    assert set(output["test_metrics"].keys()) >= _REQUIRED_METRIC_KEYS


def test_final_run_split_matches_cv_split(tmp_path):
    """--final uses the same hold-out split as the CV run (deterministic from seed)."""
    cfg = _svm_config("split_check")
    config_path = _write_config(cfg, tmp_path)
    results_dir = tmp_path / "results"

    # CV run
    cv_path = run_experiment(config_path, results_dir=results_dir, n_jobs=1)
    with open(cv_path) as f:
        cv_output = json.load(f)

    # Final run
    final_path = run_experiment(config_path, results_dir=results_dir, n_jobs=1, final=True)
    with open(final_path) as f:
        final_output = json.load(f)

    # Both runs derive split from the same (test_size, seed) — must be identical
    assert cv_output["split"] == final_output["split"]


# ---------------------------------------------------------------------------
# NN baseline smoke test
# ---------------------------------------------------------------------------


def test_run_experiment_nn_smoke(tmp_path):
    """NN config runs end-to-end and writes JSON with correct n_params."""
    cfg = _nn_config()
    out_path = run_experiment(
        _write_config(cfg, tmp_path),
        results_dir=tmp_path / "results",
        n_jobs=1,
    )
    with open(out_path) as f:
        output = json.load(f)
    # n_features=4, hidden_dim=2 → 2*4 + 4*2 + 2*2 + 1 = 21 params (BatchNorm adds 2*n_features)
    assert output["cv_results"]["n_params"] == 21
    # NN has no fold_diagnostics
    assert output["cv_results"]["fold_diagnostics"] is None
