# Part C — T-Gate Fault-Tolerance Probe: Config A (4Q Angle HEA L=1)

**Formula:** T_count(ε) ≈ 3·log₂(1/ε)  [Kliuchnikov, Maslov & Mosca 2013; Ross & Selinger 2016]

## Circuit structure

| Component | Count | T-free? |
| --- | --- | --- |
| Ry encoding rotations (data-dependent) | 4 | No |
| Ry ansatz rotations | 4 | No |
| Rz ansatz rotations | 4 | No |
| CNOT entangling gates | 3 | Yes (Clifford) |
| **Total parametric rotations** | **12** | — |

## T-count per synthesis precision

| ε | T/rotation | T encoding (4×) | T ansatz (8×) | T total (12×) | T-depth |
| --- | --- | --- | --- | --- | --- |
| 1e-2 | 20 | 80 | 160 | 240 | 60 |
| 1e-3 | 30 | 120 | 240 | 360 | 90 |
| 1e-4 | 40 | 160 | 320 | 480 | 120 |
| 1e-6 | 60 | 240 | 480 | 720 | 180 |

## Batch-inference amortization (ε = 1e-3, T/rotation = 30)

_Ansatz T-cost (8 rotations) synthesized once and reused across the batch._

| Batch size M | Total T-gates | T-gates per sample |
| --- | --- | --- |
| 1 | 360 | 360.0 |
| 10 | 1,440 | 144.0 |
| 100 | 12,240 | 122.4 |
| 1,000 | 120,240 | 120.2 |
| 10,000 | 1,200,240 | 120.0 |

## Assumptions and limitations

- Formula gives asymptotic lower bound; exact T-count per angle requires a Solovay-Kitaev synthesizer (e.g. gridsynth, pyzx-tcount).
- O(log log(1/ε)) correction omitted; < 2 T-gates at all reported ε.
- Ry and Rz treated symmetrically; the additional H conjugation for Ry is Clifford-free (0 T-gates).
- T-depth assumes no T-gate parallelism within a single-qubit rotation sequence (standard decomposition).
