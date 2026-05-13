"""Tests for Part C T-gate counting analysis."""

import json
import math
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))
from part_c_t_counting import (
    t_count_per_rotation,
    run_analysis,
    N_TOTAL_ROTATIONS,
    N_ENCODING_ROTATIONS,
    N_ANSATZ_ROTATIONS,
    N_CNOTS,
    ROTATIONS_PER_QUBIT_DEPTH,
)


class TestTCountFormula:
    def test_eps_1e3_in_range(self):
        """T-count at ε=1e-3 should be in the expected ballpark (25–50)."""
        t = t_count_per_rotation(1e-3)
        assert 25 <= t <= 50, f"Expected 25–50, got {t:.1f}"

    def test_eps_1e4_larger_than_eps_1e3(self):
        """Tighter precision → more T gates."""
        assert t_count_per_rotation(1e-4) > t_count_per_rotation(1e-3)

    def test_eps_1e2_smaller_than_eps_1e3(self):
        """Looser precision → fewer T gates."""
        assert t_count_per_rotation(1e-2) < t_count_per_rotation(1e-3)

    def test_formula_matches_3_log2(self):
        """Formula is exactly 3·log₂(1/ε)."""
        for eps in [1e-2, 1e-3, 1e-4, 1e-6]:
            expected = 3.0 * math.log2(1.0 / eps)
            assert math.isclose(t_count_per_rotation(eps), expected)

    def test_eps_1e6_in_range(self):
        """T-count at ε=1e-6 should be in the expected ballpark (55–70)."""
        t = t_count_per_rotation(1e-6)
        assert 55 <= t <= 70, f"Expected 55–70, got {t:.1f}"


class TestCircuitConstants:
    def test_total_rotations(self):
        assert N_TOTAL_ROTATIONS == 12

    def test_encoding_rotations(self):
        assert N_ENCODING_ROTATIONS == 4

    def test_ansatz_rotations(self):
        assert N_ANSATZ_ROTATIONS == 8

    def test_cnots(self):
        assert N_CNOTS == 3

    def test_depth_rotations_per_qubit(self):
        assert ROTATIONS_PER_QUBIT_DEPTH == 3


class TestRunAnalysis:
    def test_json_written(self, tmp_path):
        run_analysis(tmp_path)
        assert (tmp_path / "part_c_t_counting.json").exists()

    def test_md_written(self, tmp_path):
        run_analysis(tmp_path)
        assert (tmp_path / "part_c_t_counting.md").exists()

    def test_json_has_expected_keys(self, tmp_path):
        run_analysis(tmp_path)
        data = json.loads((tmp_path / "part_c_t_counting.json").read_text())
        for key in ["circuit", "formula", "per_epsilon", "amortization_at_eps_1e3"]:
            assert key in data

    def test_four_epsilon_rows(self, tmp_path):
        run_analysis(tmp_path)
        data = json.loads((tmp_path / "part_c_t_counting.json").read_text())
        assert len(data["per_epsilon"]) == 4

    def test_total_equals_12x_per_rotation(self, tmp_path):
        run_analysis(tmp_path)
        data = json.loads((tmp_path / "part_c_t_counting.json").read_text())
        for row in data["per_epsilon"]:
            assert row["t_total_inference"] == 12 * row["t_per_rotation"]

    def test_amortization_m1_equals_unamortized(self, tmp_path):
        """At M=1, amortized cost equals full per-inference cost."""
        run_analysis(tmp_path)
        data = json.loads((tmp_path / "part_c_t_counting.json").read_text())
        t_ref = data["amortization_at_eps_1e3"]["t_per_rotation_at_eps_1e3"]
        m1_row = data["amortization_at_eps_1e3"]["batch_sizes"][0]
        assert m1_row["batch_size_M"] == 1
        assert m1_row["t_per_sample_amortized"] == 12 * t_ref

    def test_amortization_decreasing(self, tmp_path):
        """Per-sample cost decreases monotonically with batch size."""
        run_analysis(tmp_path)
        data = json.loads((tmp_path / "part_c_t_counting.json").read_text())
        costs = [r["t_per_sample_amortized"]
                 for r in data["amortization_at_eps_1e3"]["batch_sizes"]]
        assert costs == sorted(costs, reverse=True)

    def test_md_contains_formula(self, tmp_path):
        run_analysis(tmp_path)
        md = (tmp_path / "part_c_t_counting.md").read_text()
        assert "3·log₂(1/ε)" in md
        assert "KMM" in md or "Kliuchnikov" in md
