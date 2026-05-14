# Hybrid Quantum-Classical Classification on Breast Cancer Wisconsin

**Author:** Luca
**Submission for:** Terra Quantum, QML Researcher take-home
**Date:** 2026-05-14
**Git tag:** v1.0-submission

---

## Table of contents

1. Framing
2. Code structure
3. Data handling
4. Encoding and ansatz rationales
5. Experimental setup
6. Results
    - 6.1 A methodological event before the numbers
    - 6.2 Architecture study — cross-validation results
    - 6.3 Post-CV metrics on the winner
    - 6.4 Final evaluation on the hold-out test set
7. Fault-tolerance probe (Part C)
8. Limitations and next steps
9. Conclusion
10. LLM usage disclosure

---

## 1. Framing

The task asks a direct question: in a hybrid quantum-classical classifier applied to a real dataset, does the quantum component contribute anything measurable compared to an honest classical baseline? Three parts support this question — a framework library, an empirical study, and a fault-tolerance probe.

I chose Supervised classification on Breast Cancer Wisconsin for two reasons. The first is prior experience: I worked on brain tumor segmentation from MRI during my master's, and I've dealt several times with the typical failure modes of evaluation on small clinical datasets — exactly the risk the task warning flags as central. The second is strategic: the strong classical baseline on Breast Cancer (tuned RBF-SVM near 99% AUC) makes the "does quantum help" question genuinely meaningful. On a dataset where any model lands at 70%, the comparison would be less informative.

For the centre of gravity, I co-centred on Parts A and B, leaving Part C as a lighter probe (static T-gate counting on the winning configuration). The reasoning is simple: without a solid framework (A) there is no infrastructure to run the study (B); without the study (B) the research question has no answer. Part C adds fault-tolerance context but isn't the differentiator of this work, and trying to centre all three parts at the same intensity would dilute the quality of each one.

The development time budget was roughly **23** hours of focused work across **7** days. This counts only my time; compute hours are not included. Most of my time went into design — the `decision_log.md` committed in this repo documents in 11 sections the choices I made before writing code — and into test-first implementation, where for every module I wrote interface and test scaffolding before any production code.

---

## 2. Code structure

The `qml_classifier` package separates six responsibilities into distinct modules: data loading, preprocessing, quantum encoding, ansatz, classifier model, evaluation. Each module exposes a minimal interface and hides implementation details from the rest of the system.

The separation is guided by one question: what changes independently of what else? Encoding and ansatz change together when exploring the VQC design space. The classifier (VQC, NN, SVM) changes when comparing paradigms. The evaluator never has to change — it is the impartial judge that applies the same protocol to every model.

Concretely:

**Models with an sklearn-like interface** (fit, predict, predict_proba). VQC, ClassicalNN, ClassicalSVM expose the same contract. The cross-validator does not know or care whether it is evaluating a quantum model or a classical one — it calls fit, evaluates, writes metrics. Swapping one model for another is a YAML config change, not an evaluation-code change.

**Encoding and ansatz as composable components inside the VQC.** The `encoding.apply(features, wires)` and `ansatz.apply(weights, wires)` signatures let me explore the design space (Angle vs IQP, HEA vs SEL) without rewriting the model. New encodings or ansätze are new classes, not modifications to VQC.

**Preprocessing instantiated fresh per fold via a factory function.** The preprocessor is not a shared stateful object — it is a function that produces a new pipeline at every invocation. This structurally prevents information from the test fold from contaminating the training pipeline. More on this in the next section.

What I deliberately did not abstract: the dataset (hardcoded to Breast Cancer Wisconsin since the task requires it; abstracting it would be engineering for flexibility that does not exist), the primary evaluation metric (AUC-ROC chosen with rationale, not a runtime option), the quantum backend (PennyLane required by the task). Abstracting these would add interfaces without value.

---

## 3. Data handling

The dataset has 569 samples with 30 features, derived from 10 cellular morphological characteristics × 3 statistics (mean, standard error, worst). Moderate class imbalance: 63% benign, 37% malignant.

Initial exploratory analysis revealed high redundancy across features. Pearson correlations between radius, perimeter, and area fall in the 0.987–0.998 range, a direct consequence of geometric coupling (perimeter ≈ 2π·radius). The same pattern repeats among texture-related features. This redundancy drove the choice of **PCA as dimensionality reduction**: mutual-information feature selection captures aggregated information less well, and amplitude encoding to use all 30 features would require state-preparation circuits of exponential depth — not realistic on a small simulator. The EDA also flagged that several features showed suspicious values — extreme outliers and multimodal distributions in some dimensions — which reinforced the decision to feed PCA-projected components into the model rather than raw features.

Two component configurations for the architecture study, chosen at the elbow of the scree plot:

- **4 PC**, 79.2% explained variance
- **7 PC**, 91.0% explained variance

Cohen's d on the individual PCs shows the discriminative signal is strongly concentrated: PC1 alone has d=2.49 (excellent separability), PC2–PC4 contribute moderately (d=0.23–0.47), PC5–PC7 contribute almost nothing (d=0.07–0.24). This generated a specific hypothesis to test empirically: the 4→7 PC jump should add little to the classifier's discriminative signal. The architecture study includes a 7-qubit configuration (Config C) specifically to check this — though as Section 6 explains, the empirical test on C ran into a budget constraint after the bug fix and is documented as a scope cut.

**Leakage protection.** The task warning about "suspicious values" and the known sensitivity of small clinical datasets to evaluation errors pushed me to build leakage protection into the structure rather than rely on runtime checks. The preprocessor is an `sklearn.pipeline.Pipeline` (StandardScaler → PCA → MinMaxScaler[0, π]) recreated fresh inside every CV fold via the factory function. All three components fit only on the fold's training portion; the test portion is only transformed. An explicit test (`test_no_leakage_in_pipeline`) verifies post-hoc that the fitted `scaler.mean_` matches the mean of the specific training fold, not the mean of the full dataset — if leakage were introduced for any reason, the test would fail.

---

## 4. Encoding and ansatz rationales

**Encoding: Angle as primary, IQP as secondary.**

The choice between encodings comes from a practical question: does the discriminative signal in the data require a complex representation, or does it reduce to a few latent dimensions? The data itself partially answers this. The classical SVM baseline reaches near 99% AUC with no exotic representation — an RBF kernel on 4 PCA components is enough. PC1 alone has Cohen's d = 2.49, the typical signature of nearly complete linear separability.

This suggests simple encodings should suffice. Angle encoding (Ry rotations applied to the ground state) maps the 4–7 scaled features in [0, π] directly onto qubits, one feature per qubit. It is the standard choice in the QML literature, has minimal overhead, and produces real-valued amplitudes (cos(θ/2)|0⟩ + sin(θ/2)|1⟩) that are easy to reason about analytically.

The choice of Ry over Rx or Rz is motivated: Rz(θ)|0⟩ produces only a global phase (not observable in expectation values), ruling it out as a standalone encoding. Ry and Rx are information-equivalent, but Ry produces real amplitudes, aligning with the standard QML convention (Schuld et al. 2018, Havlíček et al. 2019).

IQP encoding (Havlíček et al. 2019, in the canonical (π−xᵢ)(π−xⱼ) form for the ZZ interactions) is included as an informative counterfactual. It is classically hard to simulate for deep circuits, has the most solid theoretical motivation for "quantum advantage" in the literature, and my prior was that it would not help on this data. If IQP does not beat Angle, I have empirical evidence that encoding complexity is not the bottleneck for Breast Cancer; if it beats Angle significantly, I would need to revisit the analysis. It is a falsifiable check of the hypothesis that the task does not require exotic representations.

A small implementation note: PennyLane's `qml.IsingZZ(φ)` implements `exp(−iφ/2·Z⊗Z)`, while Havlíček et al.'s gate is `exp(iφ·Z⊗Z)`. The canonical *angle* `(π − xᵢ)(π − xⱼ)` is preserved; only the unitary convention differs. This produces a feature map with the same data-dependent structure but a different effective scaling — not strictly identical to the published Havlíček circuit, but consistent with standard PennyLane usage of `IsingZZ` for IQP-style encodings.

**Ansatz: Hardware-Efficient Ansatz (HEA) as primary, Strongly Entangling Layers (SEL) as secondary.**

Same logic. HEA L=1 with 4 qubits has 8 trainable parameters — two single-qubit rotations (Ry then Rz) per qubit, followed by a linear CNOT chain. It is the simplest model that captures both parametric expression and entanglement, the two essential ingredients. On a dataset where the classical baseline hits 99% with few parameters, starting from a parsimonious ansatz is the natural choice: try the minimal expression first, escalate if needed.

SEL (Schuld et al. 2018), with 12 parameters and three rotations per qubit plus a CNOT ring entangler, is the counterfactual: more expressive ansatz, more parameters, a potentially richer entanglement structure. If HEA L=1 reaches AUC comparable to SVM and SEL does not beat it, that is evidence that ansatz capacity is not the bottleneck. If SEL gains significantly, it indicates richer ansätze are required — useful guidance for future work.

Both HEA and SEL are evaluated at L=1, deliberately. Depth is a variable that the task spec explicitly mentions as something to study; I preferred to hold depth fixed at L=1 and vary ansatz type instead, to avoid confounding two variation axes at once.

---

## 5. Experimental setup

**Four VQC configurations in the architecture study:**

| Config | Qubits | Encoding | Ansatz | Params |
|--------|--------|----------|--------|--------|
| A | 4 | Angle | HEA L=1 | 8 |
| B | 4 | IQP | HEA L=1 | 8 |
| C | 7 | Angle | HEA L=1 | 14 |
| D | 4 | Angle | SEL L=1 | 12 |

The four configs explore three independent axes: encoding (A vs B), qubit count (A vs C), ansatz type (A vs D). I deliberately avoided varying two axes at once (no "7Q + IQP + SEL" config), so observed differences can be attributed to individual variables.

**Three parameter-matched classical baselines:**

- **Tuned RBF-SVM**, 5×5 grid search over (C, gamma) inside each CV fold
- **ClassicalNN 4d**, BatchNorm1d(4) → Linear(4→4) → ReLU → Linear(4→1) → Sigmoid, 33 parameters
- **ClassicalNN 7d**, BatchNorm1d(7) → Linear(7→4) → ReLU → Linear(4→1) → Sigmoid, 51 parameters

The NNs are parameter-favoured: they have more parameters than the VQC configs they are compared against (NN 4d has 33 params vs VQC A's 8). If the VQC still wins, the "wins despite fewer parameters" framing holds.

The BatchNorm choice came out of a specific debugging cycle. My initial NN baselines (without BatchNorm) showed a bimodal AUC distribution across folds — some runs converged to AUC ≈ 0.99, others stayed below random. The diagnosis identified the cause: always-non-negative inputs from the MinMaxScaler[0, π] (required for the VQC) produce asymmetric gradient flow through ReLU, causing dead-unit initialisations from which Adam cannot recover. BatchNorm normalises the input to zero-mean before the first Linear, eliminating the problem. The bimodal pattern disappeared completely — 0 folds below AUC 0.7 out of 150 total. I document this here because it is an example of where the preprocessing pipeline that is optimal for the VQC (MinMax to [0, π] for Ry angles) is actively harmful for a classical NN baseline; a fair comparison required handling this asymmetry explicitly.

**VQC training hyperparameters.** Adam optimiser, learning rate 0.01, 300 epochs, BCELoss applied to the (1−⟨Z⟩)/2 mapping. The measurement is `⟨Z⟩` on wire `n_qubits − 1` — the last qubit, terminal target of HEA's forward CNOT chain. This choice is the result of the measurement-wire bug discovery I describe in Section 6; the original code measured on wire 0, which silently reduced the multi-qubit circuit to a single-qubit classifier. Gradient is computed via parameter-shift (semantically equivalent to hardware execution, no autodiff shortcut). Warm-start initialisation near identity with N(0, 0.01), following Grant et al. 2019.

![Training loss curves across VQC configurations](results/figures/fig_training_curves.png)

![Gradient norms across VQC configurations](results/figures/fig_gradient_norms.png)

**Evaluation protocol.** 10 outer seeds × 5-fold stratified CV × 3 repeats = 150 fold measurements per config. A 20% hold-out test set (114 samples) is split off at the start and never touched until the final evaluation of the CV winner. Stratified splitting preserves the 37/63 ratio in every fold.

**Metrics.** Two levels, motivated by the nature of the problem.

*Level 1 — classification performance:*

- **AUC-ROC** as the primary metric: robust to threshold choice, robust to class imbalance, comparable to the QML literature
- **Recall on malignant**: clinically the metric that matters — a false negative in tumour screening is a missed case
- **MCC**: robust to class imbalance, single-number summary balancing all four confusion-matrix quadrants
- **Accuracy**: only as a reference for literature comparison, deliberately secondary

*Level 2 — quantum usefulness, post-CV on the winner:*

- **Learning curve** over training size: sample efficiency is a concrete property the task spec mentions as "useful evidence" for the quantum component
- **Effective dimension** (Abbas et al. 2021) as a supplementary metric: model capacity in a data-agnostic way, direct connection to the recent literature

I did not include F1-score or precision as primary metrics — they are derivable from the others, and AUC + recall + MCC already cover the decision space.

**Compute backend.** PennyLane 0.42 with `lightning.qubit` (C++ statevector simulator) as the main device, chosen for speed on low-qubit-count circuits and for hardware-realistic gradient semantics (parameter-shift instead of backprop). Float32 throughout (Lightning constraint). Parallelism through the joblib loky backend with `OMP_NUM_THREADS=1` per worker, 14 workers for the VQC configs (the i9-13900KF is a hybrid 8 P-core + 16 E-core CPU; 14 workers gives clean throughput while leaving one core for the OS). Development machine: Intel i9-13900KF on WSL2 Ubuntu 24.

---

## 6. Results

### 6.1 A methodological event before the numbers

During post-cross-validation analysis I ran a consistency check between Config A (4 qubits) and Config C (7 qubits). Their per-fold metrics were numerically identical to 16 decimal places — not just AUC (a ranking metric) but recall, MCC, and accuracy (functions of binary predictions). For two models with different architectures, parameter counts (8 vs 14), and input dimensions (4 PCs vs 7 PCs), this is statistically impossible.

Investigation traced the cause to a single-line measurement choice in the VQC class: the observable was `qml.PauliZ(0)`. In the Hardware-Efficient Ansatz used by Configs A, B, and C, the CNOT chain is forward-only (`CNOT(0→1), CNOT(1→2), ..., CNOT(n-2→n-1)`), so qubit 0 is exclusively a control and never a target. The Pauli-Z operator commutes through any CNOT acting as control, and trivially through CNOTs that do not involve the measured qubit. Consequently `⟨Z_0⟩` is invariant to anything happening on qubits 1 through n-1: the multi-qubit circuit silently reduces to a single-qubit classifier acting on PC1 only, regardless of the declared `n_qubits`.

This affected Configs A, B, and C identically (HEA forward chain). It did **not** affect Config D, which uses `qml.StronglyEntanglingLayers`. PennyLane's SEL template closes the CNOT ring (`CNOT(n-1→0)`), making qubit 0 a target and breaking the commutation argument.

The fix was a single-line change: measure on the terminal qubit of the chain, `qml.PauliZ(n_qubits - 1)`. Its backward lightcone covers all qubits in the circuit, so the measurement now genuinely depends on the multi-qubit state.

A systematic audit after the discovery surfaced an exactly analogous bug in `effective_dim.py`: the Fisher-matrix calculation also measured `qml.probs(wires=[0])`, which has the same pathology. The same fix applied. The buggy effective dimension had been ≈ 1.4 on 8 parameters; the corrected value sits at ≈ 4.07, which Section 6.3 interprets in detail.

Configs A and B were re-run after the fix. Config C, the most expensive, timed out under the joblib `timeout=1800s` safety net after the fix: a single 7-qubit fold did not complete within 30 minutes. Its corrected state-vector is 8× larger and the multi-qubit computation is genuinely heavier. I treat this as a documented scope cut and discuss the implications in Section 8.

The buggy results are preserved under `results/buggy_pre_measurement_fix/` for audit. The analysis below uses only the corrected versions.

I describe this discovery here in the main report, rather than in an appendix, because the discovery process is informative. Two QML-specific implementation pathologies, both invisible to standard unit tests (each component was individually correct; the bug emerged from the *combination* of measurement choice and CNOT topology), were caught by a single consistency check across experimental conditions. That check — verifying that two configurations with declared-different structure produce different numerical outputs — is the kind of safeguard I would recommend any QML evaluation pipeline include by default.

### 6.2 Architecture study — cross-validation results

All numbers from the 10 outer seeds × 5-fold stratified CV × 3 repeats protocol (150 fold measurements per config) on the 80% training pool. The full summary table is at `results/tables/summary.md`.

| Config | n_params | AUC-ROC | Recall (malignant) | MCC | Accuracy |
|---|---|---|---|---|---|
| baseline_svm (RBF, tuned) | — | 0.9935 ± 0.0063 | — | — | — |
| baseline_nn_4d | 33 | 0.9924 ± 0.0069 | — | — | — |
| baseline_nn_7d | 51 | **0.9942 ± 0.0063** | — | — | — |
| **Config A — 4Q Angle HEA** | **8** | **0.9629 ± 0.0165** | 0.6424 ± 0.0777 | 0.6944 ± 0.0672 | 0.8542 ± 0.0312 |
| Config B — 4Q IQP HEA | 8 | 0.8264 ± 0.0476 | 0.3525 ± 0.0936 | 0.3192 ± 0.1047 | 0.6983 ± 0.0395 |
| Config D — 4Q Angle SEL | 12 | 0.7004 ± 0.0828 | — | — | — |
| Config C — 7Q Angle HEA | 14 | scope cut | — | — | — |

Non-AUC metrics for the classical baselines are omitted from this table for space; the full per-config breakdown is at results/tables/summary.md. The text below cites recall, MCC, and accuracy for the VQC configs where they support the architecture-axis discussion.

![CV AUC comparison across configurations](results/figures/fig_auc_comparison.png)

![Parameter count vs AUC](results/figures/fig_param_vs_auc.png)

![Fold-level AUC distribution](results/figures/fig_fold_distribution.png)

**Headline result.** The best-performing VQC (Config A, the simplest with 8 parameters) reaches AUC 0.963, **~3 percentage points below the best classical baseline** (NN 7d at 0.994). The gap is consistent across metrics; recall on malignant — clinically the metric that matters — lags the classical models substantially.

**Architecture axes.**

*Encoding axis (A vs B).* Angle encoding (0.963) substantially outperforms IQP encoding (0.826) at identical qubit count and ansatz. Recall is the telling number: 0.642 for Angle vs 0.353 for IQP. IQP's model is biased toward predicting "benign", indicating it cannot capture the discriminative structure for the malignant class. The training diagnostics support this: IQP plateaus by epoch 125 of 300 with final gradient norm ≈ 5e-6 — the optimiser converges to a suboptimal solution that the encoding structure does not let it escape from this warm-start. This contradicts the theoretical motivation for IQP (classical hardness of the feature map) when applied to a dataset whose discriminative signal is concentrated in a linearly accessible direction (PC1 with Cohen's d = 2.49).

*Ansatz axis (A vs D).* HEA L=1 (0.963) substantially outperforms SEL L=1 (0.700). SEL's diagnostics show a healthy gradient norm of 0.032 and loss decreasing from 0.685 to 0.615 across 300 epochs — the model *is* learning, but the optimisation landscape with 12 parameters is harder to navigate than with 8, and 300 epochs of Adam at lr=0.01 are insufficient for convergence. This is not a failure of SEL as an ansatz; it is a hyperparameter mismatch (more expressive ansatz needs more training budget or a different optimiser). Within our budget, the simpler HEA wins.

*Qubit axis (A vs C).* Not directly evaluable due to Config C's scope cut. The EDA hypothesis — PC5–PC7 carry Cohen's d ≤ 0.24, near-zero discriminative power — predicts that adding qubits to access higher-order PCs should not help. The corrected Config A (4 qubits, multi-qubit entanglement across 4 PCs) reached AUC 0.963; the buggy version that effectively used only PC1 had reached 0.972. Both numbers are within ~1 std of each other, which is *consistent* with the EDA prediction that PC1 carries most of the signal, but is not a clean test of "does 7Q help over 4Q". A clean test would require running the corrected Config C; it is the cleanest single follow-up I would prioritise.

![Per-configuration metrics panel](results/figures/fig_metrics_panel.png)

### 6.3 Post-CV metrics on the winner

The Level-2 metrics — learning curve and effective dimension — were computed on Config A using the 80% training pool. Both surface dimensions of model behaviour that single-fold AUC cannot.

**Learning curve.**

The model was retrained on stratified subsamples of the training pool at six sizes — 30, 60, 121, 181, 242, and 303 samples — with three repeats per size.

![Learning curve for Config A vs SVM reference](results/figures/fig_learning_curve.png)

| Train size | Fraction of pool | Val AUC mean | Val AUC std |
|---|---|---|---|
| 30 | 8% | 0.874 | 0.063 |
| 60 | 16% | 0.919 | 0.037 |
| 121 | 33% | 0.937 | 0.021 |
| 181 | 50% | 0.964 | 0.006 |
| 242 | 67% | 0.953 | 0.018 |
| 303 | 83% | 0.962 | 0.012 |

Two observations matter for the research question:

1. *Saturation is fast.* At 30 samples (~8% of the pool) the model already reaches AUC 0.87. At 181 samples (~50%) it reaches the asymptotic 0.96. Doubling the training set from 181 to 303 produces no measurable gain. The dip at 242 (0.953 vs 0.964 at 181) is within one std and reflects the stochasticity of the subsampling protocol; it is not a real degradation. The model has extracted everything it can from this dataset by the halfway point of the training budget.

2. *The asymptote sits at ~0.96*, consistent with the CV mean of 0.9629. There is no hidden capacity that more data would unlock to close the gap with the classical baselines (~0.99). Closing the gap would require a different architecture, not a larger dataset.

**Effective dimension.**

Computed using Abbas et al. (2021)'s normalised Fisher-spectrum formula, with 100 random θ samples and 50 data points for the data expectation. Total trainable parameters: 8.

![Effective dimension for Config A vs theoretical maximum](results/figures/fig_effective_dim.png)

| n_samples | d_eff(n) | d_eff / n_params |
|---|---|---|
| 1,000 | 4.23 | 0.53 |
| 5,000 | 4.12 | 0.51 |
| 10,000 | 4.10 | 0.51 |
| 50,000 | 4.07 | 0.51 |

The asymptotic d_eff ≈ 4.07 — about half of the available parametric capacity (51% saturation). Two angles on this:

1. *The measurement-wire fix shows up here in the cleanest possible way.* The buggy version of Config A had d_eff ≈ 1.4. After the fix, d_eff is ~2.9× higher. The other qubits are now contributing measurably, exactly as the corrected lightcone analysis predicts. This is independent confirmation that the bug was real and the fix is correct.

2. *Moderate parameter redundancy remains.* The model is using its capacity, but not saturating it. This is consistent with the learning-curve plateau: Config A has extracted what its 4 effective degrees of freedom can extract, and the remaining 4 parameters are not adding discriminative power. A natural follow-up — outside this study's budget — would be to identify which parameters are redundant (Hessian spectrum or singular-value analysis of the Jacobian at the trained point) and whether a redesigned 4-parameter ansatz could match Config A's performance with fewer trainable degrees of freedom.

### 6.4 Final evaluation on the hold-out test set

The 20% hold-out test set (114 samples, 42 malignant, stratified, untouched throughout CV and bug debugging) was finally evaluated only after the architecture study and bug fix were complete. This is the single number that answers the research question.

The protocol: re-fit Config A on the full 80% training pool using the same hyperparameters as in CV (n_epochs=300, lr=0.01, σ=0.01 warm-start init, seed=0). For the SVM baseline, the same 5×5 (C, gamma) grid with inner 3-fold CV was run on the training pool, and the best estimator evaluated on the hold-out.

| Metric | VQC (Config A) | SVM (tuned) | Gap |
|---|---|---|---|
| AUC-ROC | 0.953 | **0.993** | -4.0 pp |
| Recall (malignant) | 0.714 | **0.952** | -23.8 pp |
| Precision | **0.968** | 0.930 | +3.8 pp |
| F1 | 0.822 | **0.941** | -11.9 pp |
| MCC | 0.759 | **0.906** | -14.7 pp |
| Accuracy | 0.886 | **0.956** | -7.0 pp |

Precision and F1 are included here for the clinical breakdown, even though Section 5 deliberately excluded them from the primary CV metric set. The reasoning is the same one Section 5 cited — they are derivable from recall and the confusion matrix — but on a single hold-out evaluation the marginal cost of reporting them is zero, and they make the precision-recall trade-off explicit for the discussion that follows.

The hold-out numbers are consistent with the CV protocol: VQC AUC sits at 0.953 vs CV mean 0.9629 ± 0.0165 — well within one standard deviation. SVM hold-out AUC 0.993 is essentially identical to its CV mean 0.9935. The CV protocol was not overfitting to its specific splits; the final answer is robust.

**The clinical picture, on this specific hold-out:**

- The VQC misses **12 malignant cases out of 42** (recall 0.714).
- The SVM misses **2 malignant cases out of 42** (recall 0.952).
- The VQC's precision is marginally higher (0.968 vs 0.930) — when it predicts malignant it is right slightly more often — but this is the wrong trade-off for tumour screening, where false negatives are the costly error.

There is a tendency in some published QML papers on Breast Cancer Wisconsin to report a single hold-out accuracy or AUC and stop there. The breakdown above shows why I think this is misleading: aggregate metrics can mask a substantial divergence on the metric that actually matters clinically.

---

## 7. Fault-tolerance probe (Part C)

The fault-tolerance probe takes the winning Config A and asks: how expensive would this circuit be to run on a fault-tolerant quantum computer, where every operation must be expressed in the Clifford + T gate set and the T gate dominates the cost?

The probe is a static analysis — no re-training, no quantum compute on top of what we already have. The goal is concrete numbers a fault-tolerant-compiler engineer would care about.

### Approach

Config A's circuit, per inference:

- **4 RY data-encoding rotations** (angles set by the input feature vector, vary per sample)
- **4 RY + 4 RZ ansatz rotations** (angles fixed after training, identical across all samples)
- **3 CNOT entangling gates** (Clifford, T-free)
- **1 PauliZ measurement** on qubit 3 (no synthesis cost)

CNOTs and the measurement contribute no T-gates. The full T-cost comes from the 12 parametric rotations. Each non-Clifford rotation `R(θ)` must be approximately synthesised as a sequence of Clifford + T gates to within some accuracy `ε`. The Kliuchnikov–Maslov–Mosca 2013 formula gives roughly `T_count(ε) ≈ 3·log₂(1/ε) + O(log log(1/ε))`.

### Results

Full numbers at `results/tables/part_c_t_counting.md`:

| Target accuracy ε | T / rotation | T encoding (4 rot) | T ansatz (8 rot) | T total | T-depth |
|---|---|---|---|---|---|
| 10⁻² | 20 | 80 | 160 | 240 | 60 |
| 10⁻³ | 30 | 120 | 240 | **360** | **90** |
| 10⁻⁴ | 40 | 160 | 320 | 480 | 120 |
| 10⁻⁶ | 60 | 240 | 480 | 720 | 180 |

T-depth follows from the circuit structure: each qubit sees three sequential parametric rotations (RY data, RY ansatz, RZ ansatz) before any CNOT, and other qubits parallelise. CNOTs themselves are Clifford and add no T-depth. So T-depth = 3 × T-count-per-rotation.

### Interpretation

A few hundred T-gates per inference is **modest** by fault-tolerant standards. As a reference point: recent QFT and Shor's-algorithm benchmarks on fault-tolerant hardware sit at 10⁵–10⁷ T-gates, and most NISQ-era ansätze on similar problems exceed 10³–10⁴. Config A's ~360 T-gates at ε = 10⁻³ would compile to a small fault-tolerant code-block, with the dominant resource being magic-state distillation amortised over inference batches.

**Two observations with practical implications.**

1. *The data-encoding T-cost is paid per sample*, because rotation angles change. The ansatz T-cost is paid once and can be cached. For batch inference of M samples at ε=10⁻³, total T-count = M × 120 + 240. The ansatz contribution becomes negligible relative to encoding beyond M ≈ 2–3. The encoding's 4 rotations are the irreducible per-sample floor.

2. *The dominant lever for FT cost reduction is reducing the number of data-encoding rotations*, not the ansatz. This argues for encodings that re-use rotations across qubits, or that parameterise angles by aggregated functions of input features. IQP encoding has different structure here, but on this dataset it is not competitive at the AUC level, so the question is academic in our setting.

### Limitations of this analysis

The T-counts are approximate (Kliuchnikov-style asymptotic formula). A real synthesis pass with provable accuracy bounds — using gridsynth, pyzx-tcount, or PennyLane's `clifford_t_decomposition` — would give exact per-rotation counts that depend on the specific trained parameters, with additive sub-leading corrections. T-depth is an upper bound; an optimising compiler would parallelise rotations across qubits more aggressively than our worst-case calculation. The training loop itself, if performed on fault-tolerant hardware via parameter-shift gradients, would add ~2× the per-inference T-cost per parameter per epoch — but in this study training is classical-side on a simulator, so that cost does not enter.

---

## 8. Limitations and next steps

### Scope cuts

**Config C (7Q) re-run after the bug fix.** The corrected 7-qubit circuit was computationally too expensive within our time budget: a single fold timed out at 30 minutes under the joblib `timeout=1800s` safety net. Given that the buggy version of C had been identical to A (because both effectively reduced to a 1-qubit classifier on PC1), and given that the EDA shows PC5–PC7 carry negligible discriminative signal, my prior is that the corrected C would land within ±0.01 AUC of A. A re-run with longer per-worker timeout — or fewer parallel workers, trading wall-clock for stability — is the natural follow-up.

**Hyperparameter sweep for SEL.** Config D plateaued at 300 epochs with healthy gradients — it was under-trained, not broken. A focused sweep over `n_epochs ∈ {500, 1000}` and `learning_rate ∈ {0.005, 0.02}` would likely close most of D's gap to A. This was cut because the protocol mandated identical hyperparameters across configs to isolate architecture effects from training effects, and because a SEL-specific tuning sweep would have been a separate study.

**Single dataset.** Conclusions hold for Breast Cancer Wisconsin under our preprocessing pipeline. A second dataset — a small clinical tabular benchmark with different separability structure — would test whether "more quantum complexity doesn't help" is dataset-specific or holds more broadly.

**Approximate T-count.** Part C uses the Kliuchnikov asymptotic formula, not a full Solovay-Kitaev synthesis pass. The trade-off was time: a synthesis pass would give exact per-rotation counts for the specific trained parameters but adds ~30 minutes of compute and ~150 lines of code. The literature-standard formula is sufficient for the order-of-magnitude conclusions we draw.

### Trainability concerns

The corrected Config A's training diagnostics show plateau by epoch 128 of 300 with final gradient norm ≈ 7e-6. This is the regime where barren-plateau effects start to become measurable: gradient magnitudes are small enough that further optimisation is dominated by numerical noise (the lightning.qubit backend uses float32). Three directions to address this in future work, in increasing order of intrusiveness:

1. *Larger initialisation* (σ = 0.1 instead of 0.01): trades away the Grant et al. 2019 warm-start guarantee for larger initial gradients. Risk: starting further from identity may worsen first-epoch behaviour before training catches up.
2. *Global observables* instead of local `⟨Z_{n-1}⟩`: e.g., parity across all qubits. Larger lightcone, larger gradients — but observable variance grows. The cost-function-dependent barren plateau result of Cerezo et al. (2021) quantifies this trade-off explicitly: global observables induce exponentially vanishing gradients on random shallow circuits while local observables retain polynomial scaling, which is part of the rationale for the local observable used throughout this study.
3. *Quantum Natural Gradient* (Stokes et al. 2020) instead of vanilla Adam: explicitly accounts for the geometry of the parameter manifold and is known to escape barren-plateau-adjacent regions more reliably than first-order methods. Increases per-step cost (Fisher matrix inversion) but improves iteration-count efficiency.

### What would change the conclusion

Three findings would update my belief that the quantum component does not contribute meaningfully on this dataset:

1. Config C re-run completing and showing AUC ≥ SVM's 0.99 — would indicate that more qubits *do* unlock useful capacity, contrary to EDA.
2. A deeper ansatz (HEA L=3 or L=5) on Config A reaching AUC > 0.99 — would indicate that expression depth, not encoding choice, was the limiting factor.
3. A different encoding (re-uploading style with multiple feature passes) substantially outperforming Angle — would suggest that the dataset is not as linearly separable as Cohen's d on PC1 suggests, and that quantum representations can extract structure PCA misses.

None of these is currently supported by the evidence in this submission.

### What I would build next

If this work were continued, I would prioritise, in order:

1. The corrected Config C re-run with a longer timeout — closes the qubit-count axis.
2. A learning curve for the **classical baselines** on the same training sizes — would confirm whether the VQC's sample-efficiency profile is anomalous or matches what classical models do. We did not run this in the interest of time.
3. A redesigned 4-parameter ansatz informed by the effective-dimension analysis — testing whether the redundant parameters can be removed without performance loss.
4. A second dataset where the discriminative signal is less concentrated, to test whether the "more complexity does not help" finding is dataset-specific.

---

## 9. Conclusion

The research question was whether, on Breast Cancer Wisconsin, a hybrid quantum-classical classifier's quantum component contributes anything measurable beyond what a parameter-matched classical baseline provides.

The answer, under the conditions tested, is **no**. The best-performing VQC (Config A: 4 qubits, Angle encoding, HEA L=1, 8 trainable parameters) reaches AUC 0.963 ± 0.017 on the 150-fold CV protocol and AUC 0.953 on the final hold-out test set. The best classical baseline by CV mean is the 51-parameter neural network with batch normalisation, reaching AUC 0.994. The tuned RBF-SVM, which I used as the classical anchor for the final hold-out evaluation, reaches CV AUC 0.993 and hold-out AUC 0.993 — essentially matching its CV mean. On the hold-out, the VQC reaches 0.953 and the SVM 0.993, a gap of ~4 percentage points. The gap of ~3 percentage points in CV and ~4 percentage points on the hold-out is consistent across metrics — AUC, recall on malignant, MCC, accuracy. The recall gap on the hold-out (0.71 vs 0.95) is particularly relevant for the clinical interpretation: the VQC missed 12 of 42 malignant cases, the SVM missed 2.

Including both SVM and NN architectures as classical baselines was a deliberate choice to ensure the quantum/classical gap is not an artifact of which classical model family is used as the reference. The two NN configurations (33 and 51 parameters, both with batch normalisation) reach AUC 0.992 and 0.994 respectively in CV — essentially matching the SVM at 0.993. The VQC's ~3pp gap holds against both classical paradigms (kernel methods and shallow deep networks) consistently. This rules out the alternative explanation that the VQC underperforms only because the SVM happens to be particularly well-suited to this data; a parameter-favoured NN with substantially more capacity than the VQC does not close the gap either.

Every form of added quantum complexity I tested made things worse, not better:

- A more expressive encoding (IQP) dropped AUC from 0.963 to 0.826 and produced a model with clinically inadequate recall (0.353).
- A more expressive ansatz (SEL) dropped AUC to 0.700 due to insufficient training budget for the larger parameter space.
- More qubits (7Q Config C) could not be evaluated post-fix within the time budget, but the EDA strongly predicts no improvement.

This is consistent with the ex-ante hypothesis from exploratory data analysis: the dataset's discriminative signal is concentrated in PC1 (Cohen's d = 2.49 alone), the classification problem reduces to near-linear separation, and exotic quantum representations are neither necessary nor beneficial. The VQC's role on this dataset is to confirm what classical methods already do better. The effective dimension analysis (d_eff ≈ 4 on 8 parameters) and the learning-curve plateau (saturation at ~50% of the training pool) both quantify *why*: the model has limited effective capacity, that capacity saturates quickly, and the remaining "room" in the model is not being used productively.

Beyond the null result on the research question, three quantum-specific findings emerge that I would carry to a different dataset. First, the two attempted complexity additions failed for diagnostically distinct reasons: IQP encoding plateaued with gradient ≈ 5e-6 — an architectural mismatch the optimiser cannot escape from a near-identity warm-start — while SEL ansatz showed healthy gradients (≈ 0.032) but insufficient training budget; the two failure modes are distinguishable from training diagnostics and have different remediation paths. Second, effective dimension and learning curve give concordant diagnostics: d_eff ≈ 51% saturation matches the learning-curve asymptote at 50% of the training pool, making the pair a cheap localiser of capacity ceilings without needing per-parameter gradient inspection. Third, the measurement-wire interaction with a forward CNOT chain is a class of silent failure mode invisible to standard unit tests; the Heisenberg-lightcone diagnosis used here is general and can be applied a priori to flag risky observable/entangler combinations.

The bug discovery during analysis — that two related measurement-wire choices silently reduced a class of "multi-qubit" VQC configurations to single-qubit classifiers — is itself a methodological finding worth surfacing. Both bugs were single-line fixes once diagnosed; both were caught by a routine consistency check (verifying that two configurations with declared-different structure produce different numerical outputs), not by unit tests; and one of them, in the effective-dimension calculation, would have produced a defensible but incorrect quantitative claim about model capacity if it had not been caught. The lesson I take from this is that consistency checks across experimental conditions are the right safety net for QML pipelines, not just unit tests on the components in isolation.

My recommendation for any follow-up on this work: rather than pursuing larger qubit counts or more exotic encodings on this dataset, focus on (a) datasets with a less concentrated discriminative signal where quantum representations have a fair chance to demonstrate their advantage, (b) trainability improvements (Quantum Natural Gradient, global observables) on a fixed simple baseline like Config A to characterise the trade-off between expressiveness and trainability, and (c) the fault-tolerance compilation cost analysis (Part C) extended to deeper architectures to establish at what point the FT cost becomes prohibitive relative to classical alternatives.

---

## 10. LLM usage disclosure

I used Claude (Anthropic) throughout this project as a pair-programmer and writing collaborator. Specifically:

- **Codebase scaffolding and refactoring.** Initial module structure, type hints, docstrings, and the test-first scaffolding pattern were drafted with Claude's help and then audited and revised by me. The architectural decisions (six-module separation, sklearn-like model interface, preprocessor factory pattern, the choice of what *not* to abstract) are mine; the implementation was iterative with Claude generating first drafts and me editing.
- **Bug triage.** When the NN baseline showed a bimodal AUC distribution, I described the symptom to Claude and we narrowed the cause together; the BatchNorm fix was the result of that dialogue. Similarly for the joblib WSL2 deadlock (loky backend with explicit timeout). The measurement-wire bug discovery in vqc.py and the analogous bug in effective_dim.py were *my* findings — I noticed identical metrics between Config A and Config C, traced through the Heisenberg picture of the CNOT chain, and identified the root cause; Claude confirmed the analysis and helped draft the fix.
- **Report drafting.** Earlier drafts were generated with Claude based on the decision log and experimental outputs; I rewrote them substantially after first-pass review. All quantitative claims, all interpretations of the results, and all judgements about what to emphasise are mine.

I did *not* use Claude for: experimental design choices, the choice of which axes to vary in the architecture study, the interpretation of the learning curve and effective dimension numbers, the bug-discovery diagnosis itself, or any final claim about whether the quantum component helps. Those were mine.

---

## References

- Abbas, A. et al. (2021). The power of quantum neural networks. *Nature Communications* 12, 2631. arXiv:2011.00027 — used for effective-dimension formula (Section 6.3).
- Cerezo, M. et al. (2021). Cost function dependent barren plateaus in shallow parametrized quantum circuits. *Nature Communications* 12, 1791. arXiv:2001.00550 — local vs global observable trade-off (Section 8).
- Grant, E. et al. (2019). An initialization strategy for addressing barren plateaus in parametrized quantum circuits. *Quantum* 3, 214. arXiv:1903.05076 — warm-start near-identity initialisation (Section 5).
- Havlíček, V. et al. (2019). Supervised learning with quantum-enhanced feature spaces. *Nature* 567, 209–212. arXiv:1804.11326 — IQP encoding (Section 4).
- Kliuchnikov, V., Maslov, D. & Mosca, M. (2013). Fast and efficient exact synthesis of single qubit unitaries generated by Clifford and T gates. *Quantum Information & Computation* 13, 607–630. arXiv:1206.5236 — T-count asymptotic formula (Section 7).
- Schuld, M. et al. (2018). Circuit-centric quantum classifiers. arXiv:1804.00633 — Strongly Entangling Layers ansatz (Section 4).
- Stokes, J. et al. (2020). Quantum Natural Gradient. *Quantum* 4, 269. arXiv:1909.02108 — referenced as future direction (Section 8).