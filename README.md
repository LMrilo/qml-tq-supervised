# qml-tq-supervised

Hybrid quantum-classical classifier on the Breast Cancer Wisconsin (Diagnostic)
dataset, built for a Quantum Machine Learning Researcher take-home assignment at
Terra Quantum.

The central research question: *does the quantum component contribute anything
beyond a parameter-matched classical baseline?*

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

---

## Running experiments

Each experiment is driven by a YAML config file in `configs/`.

```bash
python experiments/run_experiment.py --config configs/vqc_4q_angle_hea.yaml --n-jobs 14
python experiments/run_experiment.py --config configs/baseline_svm.yaml       --n-jobs 24
python experiments/run_experiment.py --config configs/baseline_nn_4d.yaml     --n-jobs 24
```

To launch the full architecture study in one shot:

```bash
bash experiments/launch_study.sh
```

Results are written to `results/<experiment_name>.json`.

---

## Post-CV metrics and final test

After the CV winner is identified, run the Level-2 metrics (learning curve +
effective dimension) for Config A:

```bash
python experiments/run_post_cv_only.py \
    --config configs/vqc_4q_angle_hea.yaml \
    --results-file results/vqc_4q_angle_hea.json \
    --n-jobs 14
```

One-time hold-out test evaluation (Config A VQC + RBF-SVM baseline):

```bash
python experiments/run_final_test.py --n-jobs 14
```

Saves to `results/final_test_holdout.json`. Aborts if that file already exists.

---

## Reproducing figures and tables

After all experiment JSONs are present in `results/`, run:

```bash
python experiments/analyze_results.py
```

This produces:

| Output | Path |
|--------|------|
| Summary table (CSV) | `results/tables/summary.csv` |
| Summary table (Markdown) | `results/tables/summary.md` |
| Pairwise Wilcoxon significance | `results/tables/pairwise_significance.csv` |
| AUC comparison bar chart | `results/figures/fig_auc_comparison.{pdf,png}` |
| All-metrics panel | `results/figures/fig_metrics_panel.{pdf,png}` |
| Per-fold AUC distribution | `results/figures/fig_fold_distribution.{pdf,png}` |
| VQC training curves | `results/figures/fig_training_curves.{pdf,png}` |
| VQC gradient norms | `results/figures/fig_gradient_norms.{pdf,png}` |
| Parameter count vs AUC | `results/figures/fig_param_vs_auc.{pdf,png}` |

To use a different results directory:

```bash
python experiments/analyze_results.py --input-dir path/to/results --output-dir path/to/output
```

Post-CV figures (learning curve + effective dimension for Config A):

```bash
python experiments/plot_post_cv.py
```

Writes `results/figures/fig_learning_curve.{pdf,png}` and `results/figures/fig_effective_dim.{pdf,png}`.

---

## Tests

```bash
python3 -m pytest tests/ -q
```

---

## Development workflow

The full write-up is in **`report.md`** in the repo root.

This project was implemented with Claude Code (Anthropic) acting as a coding
assistant, working from a pre-authored `decision_log.md` that captures all
design decisions. The decision log was written independently by the author
before implementation began; Claude Code was used to translate those decisions
into working code under active review.

See the LLM usage disclosure in `report.md` for a detailed account of what
was proposed by Claude vs. driven by the author.
