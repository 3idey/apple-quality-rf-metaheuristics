# Crayfish Optimization Algorithm (CrayfishOA) for Random Forest Tuning — Person 3

Part of a team project comparing five recent metaheuristics from MEALPY on the same task: tuning a
`RandomForestClassifier` on the Apple Quality dataset (binary target `Quality`). This folder is **Person 3's part**:
the Crayfish Optimization Algorithm (Jia, Rao, Wen & Mirjalili, 2023, *Artificial Intelligence Review* 56(Suppl 2),
1919–1979, https://doi.org/10.1007/s10462-023-10567-4), implemented as MEALPY's `OriginalCrayfishOA`.

All settings follow the team's shared methodology (`docs/SC_Tasks.pdf`):
- **Split:** 70/15/15, stratified, `random_state=42`.
- **Search space:** four integer hyperparameters (`n_estimators` 50–300, `max_depth` 3–30, `min_samples_split` 2–20, `min_samples_leaf` 1–10).
- **Fitness:** `1 − F1-macro` on the validation set.
- **Optimizer:** population 30, 50 iterations, 1,530 evaluations per run.
- **Runs:** 10 runs with the shared seeds.

## Folder layout

```
notebook/  CrayfishOA_RF_Optimization.ipynb   full write-up: literature review → analysis (Stages 1–8)
src/       crayfish_lib.py                    shared code; PROJECT_ROOT and all paths are defined here
           run_experiments.py                 resumable runner for the 10 runs
data/      apple_quality.csv                  dataset (not included in the zip)
           split_indices.json                 train/val/test row indices (= original A_id)
results/   CrayfishOA_*.csv, Baseline_test_results.csv   required output tables
           CrayfishOA_test_predictions.npy, Baseline_test_predictions.npy   saved test predictions
figures/   CrayfishOA_*.png                   convergence, boxplot, execution time, corner share
raw_runs/  per-run evaluation logs + summaries, run.log, environment.json
docs/      SC_Tasks.pdf                       team task description
requirements.txt                              exact package versions
```

## Environment

Python 3.12, with **MEALPY installed from GitHub commit `46b9850bdd6949a992372d03ed280b6302807d8d`**
(it reports version 3.1.0). The PyPI release 3.0.3 does not contain `OriginalCrayfishOA`.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name person3-crayfish   # optional: the notebook's kernel
```

Recorded run environment: Python 3.12.16, scikit-learn 1.10.0, NumPy 2.5.5, pandas 3.1.2, Fedora 44 (Linux 7.3.5),
Intel Core i5-1155G7 (4 cores / 8 threads), 7.4 GiB RAM.

## How to re-run

From the project root:

```bash
# 1) The 10 optimization runs (~50 min). Resumable: finished runs in raw_runs/ are skipped.
systemd-inhibit --what=sleep:idle --why="CrayfishOA runs" \
    nohup .venv/bin/python src/run_experiments.py > raw_runs/run.log 2>&1 &
tail -f raw_runs/run.log

# 2) The notebook (reads raw_runs/, writes results/ and figures/)
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebook/CrayfishOA_RF_Optimization.ipynb
```

The test set is evaluated **only once** per model. The CrayfishOA test cell evaluates only if
`results/CrayfishOA_test_results.csv` does not exist. The baseline test cell evaluates only if
`results/Baseline_test_results.csv` or `results/Baseline_test_predictions.npy` is missing. Otherwise both load the
saved results, and the baseline's validation score is still recomputed. The notebook needs `data/apple_quality.csv` and the `raw_runs/`
folder, neither of which is in the zip.

## Key results

| | Baseline RF (200/11/5/3) | CrayfishOA best (Run 1: 62/22/2/2) |
|---|---|---|
| Validation F1-macro | 0.8616 | 0.8750 |
| Validation accuracy | 0.8617 (517/600) | 0.8750 (525/600) |
| **Test F1-macro** | **0.8665** | **0.8648** |
| **Test accuracy** | **0.8667 (520/600)** | **0.8650 (519/600)** |

Over the 10 runs, best fitness (1 − F1) was: best 0.1250, average 0.1265, worst 0.1300, SD 0.0018. Mean execution time was 289 s per run.

- **Validation vs. test:** the +8-apple gain on validation did not carry over to the test set (−1 apple). The exact McNemar test gives p = 1.000, so on unseen data the tuned model is equivalent to the baseline. The validation gain is selection overfitting to the 600-sample validation set.
- **Wasted budget:** COA's direct-feeding update (Eq. 14 in the MEALPY numbering) clips to the lower-bound corner (50, 3, 2, 1). On average 42.5% of evaluations were that single configuration, leaving about 400 distinct configurations per run. This is the algorithm's own behaviour and was not changed.

Equations and constants were verified against the MEALPY 3.1.0 implementation (commit 46b9850) and two independent
open-access descriptions (Biomimetics 9(6):361; arXiv:2503.02700). The original paper's full text was not accessible.
