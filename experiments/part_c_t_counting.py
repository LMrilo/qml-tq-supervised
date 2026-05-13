"""Part C — Fault-tolerance probe: static T-gate analysis of Config A circuit.

Computes T-gate counts and T-depth for the Config A VQC circuit using the
asymptotic approximation formula from Kliuchnikov, Maslov & Mosca (2013).
No quantum simulation or trained parameters are required — this is a purely
analytic estimate based on circuit structure.

Circuit structure (Config A — 4Q Angle HEA L=1):
    Encoding:   4 × Ry(x_i)          — data-dependent, 1 per qubit
    Ansatz:     4 × Ry(θ_i)          — fixed after training
                4 × Rz(φ_i)          — fixed after training
    Entangling: 3 × CNOT             — Clifford, T-free
    Measurement: 1 × PauliZ(wire=3)  — no synthesis cost
    ─────────────────────────────────
    Total parametric rotations: 12 (4 encoding + 8 ansatz)

T-gate cost formula (Kliuchnikov, Maslov & Mosca 2013; Ross & Selinger 2016):
    T_count(ε) ≈ 3 · log₂(1/ε)

    This is a lower bound from the Clifford+T counting argument (the set of
    Clifford+T circuits of T-count k has size O(k · 2^(2k)), which must cover
    all 1/ε single-qubit rotations to precision ε, giving k ≳ log₂(1/ε)/2.
    The coefficient 3 comes from the ε-net structure; the formula matches
    empirical results from gridsynth and other exact synthesizers to within
    a small additive constant.

References:
    [KMM13] V. Kliuchnikov, D. Maslov, M. Mosca,
            "Asymptotically Optimal Approximating Clifford+T Circuits",
            Proc. FOCS 2013. https://doi.org/10.1109/FOCS.2013.47

    [RS16]  N. J. Ross, P. Selinger,
            "Optimal ancilla-free Clifford+T approximation of z-rotations",
            Quantum Inf. Comput. 16(11-12), 2016.
            https://arxiv.org/abs/1403.2975

Assumptions and limitations:
    - Formula gives per-rotation approximate T-count; actual T-count for a
      specific trained angle depends on its binary representation and requires
      a synthesizer (e.g. gridsynth, pyzx) to compute exactly.
    - Ry and Rz rotations are treated symmetrically (same T-cost formula).
      In practice Rz is synthesized exactly in Clifford+T; Ry requires one
      additional conjugation by H, adding 0 T gates (H is Clifford).
    - CNOT gates are Clifford-group elements — T-count = 0 exactly.
    - T-depth assumes rotations on the same qubit are in series (standard
      single-qubit decomposition) and rotations on different qubits are
      in parallel (no cross-qubit T gates needed).
    - The O(log log(1/ε)) term in the full KMM formula is omitted; at
      ε ∈ {1e-2, …, 1e-6} this correction is < 2 T gates.

Usage:
    python experiments/part_c_t_counting.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path


# ---------------------------------------------------------------------------
# Circuit constants — Config A (4Q Angle HEA L=1)
# ---------------------------------------------------------------------------

N_QUBITS = 4
N_LAYERS = 1

# Parametric rotations
N_ENCODING_ROTATIONS = N_QUBITS          # Ry per qubit (data-dependent)
N_ANSATZ_ROTATIONS = 2 * N_QUBITS * N_LAYERS  # Ry + Rz per qubit per layer
N_TOTAL_ROTATIONS = N_ENCODING_ROTATIONS + N_ANSATZ_ROTATIONS

# Clifford gates (T-free)
N_CNOTS = N_QUBITS - 1                   # forward chain: 3 CNOTs

# Rotations per qubit on the critical path: Ry(data) + Ry(ansatz) + Rz(ansatz)
ROTATIONS_PER_QUBIT_DEPTH = 3


# ---------------------------------------------------------------------------
# KMM / Ross-Selinger T-count formula
# ---------------------------------------------------------------------------

def t_count_per_rotation(epsilon: float) -> float:
    """T-gate count to approximate one single-qubit rotation to precision ε.

    Uses T_count(ε) ≈ 3 · log₂(1/ε) [KMM13, RS16].

    Args:
        epsilon: Synthesis precision (diamond-norm error per gate).

    Returns:
        Approximate T-count as a float (round for integer estimates).
    """
    return 3.0 * math.log2(1.0 / epsilon)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def run_analysis(output_dir: Path) -> dict:
    """Compute all T-gate metrics and write output files.

    Args:
        output_dir: Directory for JSON and Markdown outputs.

    Returns:
        Results dict (also written to disk).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    epsilons = [1e-2, 1e-3, 1e-4, 1e-6]
    epsilon_labels = ["1e-2", "1e-3", "1e-4", "1e-6"]

    per_rotation: list[dict] = []
    for eps, label in zip(epsilons, epsilon_labels):
        t_per = t_count_per_rotation(eps)
        t_per_rounded = round(t_per)

        t_total_inference = N_TOTAL_ROTATIONS * t_per_rounded
        t_encoding = N_ENCODING_ROTATIONS * t_per_rounded
        t_ansatz = N_ANSATZ_ROTATIONS * t_per_rounded

        # T-depth: rotations on each qubit are sequential;
        # qubits run in parallel (CNOTs are T-free Clifford)
        t_depth = ROTATIONS_PER_QUBIT_DEPTH * t_per_rounded

        per_rotation.append({
            "epsilon": eps,
            "epsilon_label": label,
            "t_per_rotation": t_per_rounded,
            "t_encoding": t_encoding,
            "t_ansatz": t_ansatz,
            "t_total_inference": t_total_inference,
            "t_depth": t_depth,
        })

    # Amortization analysis at ε = 1e-3 (the canonical reporting precision)
    t_ref = round(t_count_per_rotation(1e-3))
    amortization: list[dict] = []
    for m in [1, 10, 100, 1000, 10000]:
        t_total_batch = m * N_ENCODING_ROTATIONS * t_ref + N_ANSATZ_ROTATIONS * t_ref
        t_per_sample = t_total_batch / m
        amortization.append({
            "batch_size_M": m,
            "t_total_batch": t_total_batch,
            "t_per_sample_amortized": round(t_per_sample, 2),
        })

    results = {
        "circuit": {
            "config": "vqc_4q_angle_hea (Config A)",
            "n_qubits": N_QUBITS,
            "n_layers": N_LAYERS,
            "n_encoding_rotations": N_ENCODING_ROTATIONS,
            "n_ansatz_rotations": N_ANSATZ_ROTATIONS,
            "n_total_rotations": N_TOTAL_ROTATIONS,
            "n_cnots": N_CNOTS,
            "rotations_per_qubit_critical_path": ROTATIONS_PER_QUBIT_DEPTH,
        },
        "formula": "T_count(ε) ≈ 3·log₂(1/ε)  [KMM13 / RS16]",
        "per_epsilon": per_rotation,
        "amortization_at_eps_1e3": {
            "description": (
                "Batch inference cost: ansatz rotations synthesized once "
                "(fixed weights), encoding re-synthesized per sample."
            ),
            "t_per_rotation_at_eps_1e3": t_ref,
            "batch_sizes": amortization,
        },
        "limitations": [
            "Formula gives asymptotic lower bound; exact T-count per angle "
            "requires a Solovay-Kitaev synthesizer (e.g. gridsynth, pyzx-tcount).",
            "O(log log(1/ε)) correction omitted; < 2 T-gates at all reported ε.",
            "Ry and Rz treated symmetrically; the additional H conjugation for "
            "Ry is Clifford-free (0 T-gates).",
            "T-depth assumes no T-gate parallelism within a single-qubit "
            "rotation sequence (standard decomposition).",
        ],
    }

    # Write JSON
    json_path = output_dir / "part_c_t_counting.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # Write Markdown table
    md_path = output_dir / "part_c_t_counting.md"
    _write_markdown(results, md_path)

    return results


def _write_markdown(results: dict, path: Path) -> None:
    lines = [
        "# Part C — T-Gate Fault-Tolerance Probe: Config A (4Q Angle HEA L=1)",
        "",
        "**Formula:** T_count(ε) ≈ 3·log₂(1/ε)  "
        "[Kliuchnikov, Maslov & Mosca 2013; Ross & Selinger 2016]",
        "",
        "## Circuit structure",
        "",
        f"| Component | Count | T-free? |",
        f"| --- | --- | --- |",
        f"| Ry encoding rotations (data-dependent) | {results['circuit']['n_encoding_rotations']} | No |",
        f"| Ry ansatz rotations | 4 | No |",
        f"| Rz ansatz rotations | 4 | No |",
        f"| CNOT entangling gates | {results['circuit']['n_cnots']} | Yes (Clifford) |",
        f"| **Total parametric rotations** | **{results['circuit']['n_total_rotations']}** | — |",
        "",
        "## T-count per synthesis precision",
        "",
        "| ε | T/rotation | T encoding (4×) | T ansatz (8×) | T total (12×) | T-depth |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for row in results["per_epsilon"]:
        lines.append(
            f"| {row['epsilon_label']} "
            f"| {row['t_per_rotation']} "
            f"| {row['t_encoding']} "
            f"| {row['t_ansatz']} "
            f"| {row['t_total_inference']} "
            f"| {row['t_depth']} |"
        )

    t_ref = results["amortization_at_eps_1e3"]["t_per_rotation_at_eps_1e3"]
    lines += [
        "",
        f"## Batch-inference amortization (ε = 1e-3, T/rotation = {t_ref})",
        "",
        "_Ansatz T-cost (8 rotations) synthesized once and reused across the batch._",
        "",
        "| Batch size M | Total T-gates | T-gates per sample |",
        "| --- | --- | --- |",
    ]
    for row in results["amortization_at_eps_1e3"]["batch_sizes"]:
        lines.append(
            f"| {row['batch_size_M']:,} "
            f"| {row['t_total_batch']:,} "
            f"| {row['t_per_sample_amortized']:.1f} |"
        )

    lines += [
        "",
        "## Assumptions and limitations",
        "",
    ]
    for lim in results["limitations"]:
        lines.append(f"- {lim}")

    path.write_text("\n".join(lines) + "\n")


def _print_results(results: dict) -> None:
    print("\n=== Part C: T-Gate Fault-Tolerance Probe — Config A ===")
    print(f"Circuit: {results['circuit']['config']}")
    print(f"Formula: {results['formula']}\n")

    print(f"{'ε':<8} {'T/rotation':<12} {'T encoding':<13} {'T ansatz':<11} {'T total':<10} {'T-depth'}")
    print("-" * 68)
    for row in results["per_epsilon"]:
        print(
            f"{row['epsilon_label']:<8} {row['t_per_rotation']:<12} "
            f"{row['t_encoding']:<13} {row['t_ansatz']:<11} "
            f"{row['t_total_inference']:<10} {row['t_depth']}"
        )

    t_ref = results["amortization_at_eps_1e3"]["t_per_rotation_at_eps_1e3"]
    print(f"\nBatch amortization at ε=1e-3 (T/rotation={t_ref}):")
    print(f"  {'M':<8} {'Total T':<12} {'T/sample'}")
    print("  " + "-" * 32)
    for row in results["amortization_at_eps_1e3"]["batch_sizes"]:
        print(f"  {row['batch_size_M']:<8} {row['t_total_batch']:<12} {row['t_per_sample_amortized']:.1f}")


if __name__ == "__main__":
    repo_root = Path(__file__).parent.parent
    output_dir = repo_root / "results" / "tables"

    results = run_analysis(output_dir)
    _print_results(results)

    print(f"\nJSON → results/tables/part_c_t_counting.json")
    print(f"MD   → results/tables/part_c_t_counting.md")
