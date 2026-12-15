# Metaheuristic hyperparameter tuning of Random Forest on Apple Quality

This is a Soft Computing team project. Five recent metaheuristics from the [MEALPY](https://github.com/thieu1995/mealpy) library tune the same four Random Forest hyperparameters on the same dataset, with the same evaluation budget. We compare them with descriptive statistics, convergence analysis, and pairwise Wilcoxon signed-rank tests with Holm correction.

| Member | Algorithm | MEALPY class | Folder |
|---|---|---|---|
| Person 1 | Secretary Bird Optimization Algorithm (SBOA) | `OriginalSBOA` | [algorithms/SBOA](algorithms/SBOA) |
| Person 2 | Market Game Optimization Algorithm (MGOA) | `OriginalMGOA` | [algorithms/MGOA](algorithms/MGOA) |
| Person 3 | RIME optimizer (RIME) | `OriginalRIME` | [algorithms/RIME](algorithms/RIME) |
| Person 4 | Geometric Mean Optimizer (GMO) | `OriginalGMO` | [algorithms/GMO](algorithms/GMO) |
| Person 5 | Kepler Optimization Algorithm (KOA) | `OriginalKOA` | [algorithms/KOA](algorithms/KOA) |

The comparison of all five algorithms (Task 6) is in [comparison](comparison).

## Main findings

All five algorithms beat the default Random Forest. Compared with each member's baseline, Validation F1-Macro rose by 0.017 to 0.020 and Test F1-Macro by 0.0017 to 0.0100.

GMO found the best single solution: run 6 (seed 789) reached a fitness of 0.119801, which is a Validation F1-Macro of 0.8802. KOA had the best average fitness (0.122297) and the lowest standard deviation (0.000878), with all 10 runs finishing between 0.1215 and 0.1231. KOA also scored highest on the Test set, with F1-Macro 0.8732 and Accuracy 0.8733.

RIME and SBOA converged fastest. Both reached 90% of their total improvement after about 330 to 370 evaluations, but they stopped at worse values. KOA and GMO kept improving later in the budget. SBOA had the shortest run time, although the members used different machines.

The Friedman test found a difference among the five algorithms (p = 0.0036), and KOA had the best mean rank (1.75). After Holm correction, only SBOA vs KOA is significant (adjusted p = 0.0195). The tests do not separate any other pair, so the smaller gaps between the other algorithms are not evidence that one is better.

## Problem and shared protocol

The team agreed on these rules before any run.

| Item | Value |
|---|---|
| Dataset | [Apple Quality](https://www.kaggle.com/datasets/nelgiriyewithana/apple-quality): 4,000 apples, 7 numeric features, binary target `Quality` (2,004 good, 1,996 bad) |
| Cleaning | Drop the text footer row (`Created_by_Nidula_Elgiriyewithana`) and the `A_id` column. There are no missing values or duplicate rows after that. |
| Split | Train 70% / Validation 15% / Test 15%, stratified, `random_state=42` |
| Model | `RandomForestClassifier` with `max_features='sqrt'` and `random_state=42`. Other settings are left at their defaults. |
| Tuned hyperparameters | `n_estimators` 50 to 300, `max_depth` 3 to 30, `min_samples_split` 2 to 20, `min_samples_leaf` 1 to 10. The search is continuous and values are rounded to integers. |
| Fitness (minimized) | 1 minus Validation F1-Macro. Validation Accuracy is recorded as well. |
| Search settings | Population 30, 50 iterations, 10 independent runs |
| Seeds | 42, 100, 123, 202, 456, 789, 1010, 2024, 3030, 4040 |
| Budget | At most 1,530 fitness evaluations per run (30 + 50 x 30). Every run used exactly 1,530. |
| Final test | The best run (lowest fitness) is refit on Train + Validation and scored once on the untouched Test set. |
| Baseline | The team notebook's Random Forest: `n_estimators=200, max_depth=11, min_samples_split=5, min_samples_leaf=3` |

## Repository layout

```
data/apple_quality.csv              the dataset (one shared copy)
baseline/                           team baseline notebook (data checks + default RF)
algorithms/<ALGO>/                  each member's notebook, report and results
    *_runs_results.csv              10 runs: fitness, Val F1, Val Acc, params, time, evaluations
    *_convergence_history.csv       best-so-far fitness after every evaluation
    *_test_results.csv              final Test Accuracy and F1-Macro of the selected run
    *_best_solution.csv, *_vs_baseline.csv, plots, ...
comparison/compare.py               Task 6 script: merges all results, runs the statistics, draws the figures
comparison/results/                 Tables 1 to 3 and secondary analyses (CSV)
comparison/figures/                 the five required figures
```

| | Notebook | Report |
|---|---|---|
| SBOA | `SBOA_Algorithm.ipynb` | `SBOA_Report.docx` |
| MGOA | not included | `MGOA_Report.docx` |
| RIME | `RIME_Algorithm.ipynb` | `RIME_Results_Report.docx` |
| GMO | `GMO_Random_Forest.ipynb` | `GMO_Report.docx` |
| KOA | `KOA_Optimization.ipynb` and `shared_setup.py` | `report/KOA_Literature_Review.md`, `report/KOA_Results_Analysis.md` |

MGOA has a convergence analysis table and a convergence plot in place of a per-evaluation history file.

## Results

`comparison/compare.py` produces every number below and saves it in `comparison/results/`.

### Table 1: baseline vs the best solution of each algorithm

| Algorithm | Run | Seed | n_estimators | max_depth | min_samples_split | min_samples_leaf | Val F1 | Val Acc | Test F1 | Test Acc | Baseline Test F1 | Test F1 gain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SBOA | 2 | 100 | 195 | 15 | 3 | 1 | 0.8783 | 0.8783 | 0.8682 | 0.8683 | 0.8665 | +0.0017 |
| MGOA | 1 | 42 | 199 | 15 | 3 | 1 | 0.8783 | 0.8783 | 0.8682 | 0.8683 | 0.8665 | +0.0017 |
| RIME | 1 | 42 | 195 | 15 | 3 | 1 | 0.8783 | 0.8783 | 0.8682 | 0.8683 | 0.8665 | +0.0017 |
| GMO | 6 | 789 | 98 | 22 | 7 | 1 | 0.8802 | 0.8802 | 0.8699 | 0.8700 | 0.8631 | +0.0067 |
| KOA | 2 | 100 | 111 | 29 | 7 | 1 | 0.8785 | 0.8785 | 0.8732 | 0.8733 | 0.8631 | +0.0100 |

SBOA, MGOA and RIME all landed on about 195 trees with depth 15, split 3 and leaf 1, so they share the same test score. GMO and KOA chose fewer, deeper trees with `min_samples_split=7`.

### Table 2: overall performance over 10 runs

| Algorithm | Best fitness | Average fitness | Worst fitness | Std | Avg Val F1 | Avg Val Acc | Avg time (s) | Rank (average) |
|---|---|---|---|---|---|---|---|---|
| SBOA | 0.121683 | 0.124176 | 0.125017 | 0.001413 | 0.8758 | 0.8758 | 316 | 4 |
| MGOA | 0.121683 | 0.123843 | 0.125017 | 0.001576 | 0.8762 | 0.8762 | 1651 | 3 |
| RIME | 0.121683 | 0.125011 | 0.130006 | 0.002830 | 0.8750 | 0.8750 | 1399 | 5 |
| GMO | **0.119801** | 0.122801 | 0.126484 | 0.001894 | 0.8772 | 0.8772 | 1377 | 2 |
| KOA | 0.121464 | **0.122297** | **0.123137** | **0.000878** | **0.8777** | **0.8777** | 947 | **1** |

Fitness is 1 minus Validation F1-Macro, so lower is better. Std is the sample standard deviation (ddof = 1) of the 10 final fitness values.

### Table 3: pairwise Wilcoxon signed-rank tests on Validation F1-Macro

Runs are paired by seed and the test is two-sided. Ties (zero differences) are dropped with `zero_method="wilcox"`. Values are rounded to 6 decimals first, the precision of the MGOA results. Holm correction covers the 10 comparisons at alpha = 0.05. "Wins A" counts the seeds where the first algorithm had the higher Validation F1.

| Pair | Wins A | Wins B | Ties | W statistic | Raw p | Holm p | Significant |
|---|---|---|---|---|---|---|---|
| SBOA vs MGOA | 4 | 5 | 1 | 17.5 | 0.5859 | 1.0000 | No |
| SBOA vs RIME | 5 | 3 | 2 | 11.5 | 0.4062 | 1.0000 | No |
| SBOA vs GMO | 2 | 8 | 0 | 13.0 | 0.1602 | 0.8008 | No |
| SBOA vs KOA | 0 | 10 | 0 | 0.0 | 0.0020 | **0.0195** | **Yes** |
| MGOA vs RIME | 4 | 4 | 2 | 14.0 | 0.6406 | 1.0000 | No |
| MGOA vs GMO | 2 | 8 | 0 | 9.0 | 0.0645 | 0.3867 | No |
| MGOA vs KOA | 2 | 8 | 0 | 5.0 | 0.0176 | 0.1406 | No |
| RIME vs GMO | 1 | 9 | 0 | 4.0 | 0.0137 | 0.1230 | No |
| RIME vs KOA | 2 | 8 | 0 | 5.0 | 0.0195 | 0.1406 | No |
| GMO vs KOA | 3 | 6 | 1 | 16.0 | 0.4766 | 1.0000 | No |

KOA had a higher Validation F1 than SBOA on all 10 seeds, and this is the only difference that survives Holm correction. MGOA vs KOA, RIME vs GMO and RIME vs KOA have raw p-values below 0.05, but they lose significance after correction, so they are trends. GMO and KOA, the two strongest algorithms, are statistically tied (p = 0.48).

A secondary analysis on Validation Accuracy (`comparison/results/secondary_wilcoxon_holm_accuracy.csv`) gives the same result: only SBOA vs KOA is significant (Holm p = 0.0195).

As an extra check, a Friedman test over the 10 seeds gives chi2 = 15.63 and p = 0.0036. Mean ranks (1 = best) are KOA 1.75, GMO 2.15, MGOA 3.55, SBOA 3.75 and RIME 3.80.

### Convergence

The table gives the mean number of evaluations each algorithm needed to reach 50%, 90% and 100% of a run's total improvement. The SBOA, RIME and MGOA notebooks use this definition, and the script applies it to every algorithm in the same way.

| Algorithm | 50% | 90% | 100% (last improvement) |
|---|---|---|---|
| SBOA | 31.4 | 365.8 | 796.9 |
| MGOA | 43.4 | 755.3 | 1172.7 |
| RIME | 27.5 | 328.2 | 676.5 |
| GMO | 96.7 | 753.6 | 1029.5 |
| KOA | 65.8 | 542.0 | 935.7 |

Mean best-so-far fitness at checkpoints, for the algorithms with a history file:

| Evaluation | SBOA | RIME | GMO | KOA |
|---|---|---|---|---|
| 30 | 0.13503 | 0.13503 | 0.13445 | 0.13445 |
| 330 | 0.12634 | 0.12735 | 0.12796 | 0.12596 |
| 630 | 0.12534 | 0.12568 | 0.12513 | 0.12396 |
| 930 | 0.12484 | 0.12551 | 0.12463 | 0.12296 |
| 1530 | 0.12418 | 0.12501 | 0.12280 | 0.12230 |

RIME and SBOA improve quickly and then stall around 0.125, which looks like premature convergence. KOA leads from about evaluation 330 and keeps improving. GMO starts slowest: it needs the most evaluations to reach 50% of its improvement and has the worst mean at evaluation 330. It keeps finding better solutions until the budget runs out, and it produced the best single solution.

### Figures

| | |
|---|---|
| ![Convergence](comparison/figures/fig1_convergence_curves.png) | ![Boxplot](comparison/figures/fig2_fitness_boxplot.png) |
| ![Time](comparison/figures/fig3_execution_time.png) | ![Validation F1](comparison/figures/fig4_validation_f1.png) |
| ![Test](comparison/figures/fig5_test_accuracy_f1.png) | ![MGOA convergence](algorithms/MGOA/results/MGOA_convergence_curve.png) |

The last figure is the MGOA member's own convergence plot.

## Answers to the report questions

1. Best solution: GMO, with fitness 0.119801 (Validation F1-Macro 0.8802).
2. Best average performance: KOA (average fitness 0.122297), with GMO close behind (0.122801).
3. Most stable: KOA, with std 0.000878 and a range of 0.0017. RIME was the least stable (std 0.002830, with one run at 0.1300).
4. Fastest convergence: RIME and then SBOA, measured by evaluations to 50% and 90% of improvement. Both ended at worse final values.
5. Least execution time: SBOA, at 316 s per run on average, measured on a faster machine than the others.
6. Statistical significance: only SBOA vs KOA is significant after Holm correction.
7. Did optimization improve the baseline? Yes. All five raised Validation F1-Macro by 0.017 to 0.020 and Test F1-Macro by 0.0017 to 0.0100.
8. Why might one algorithm do better? KOA and GMO keep exploiting late in the search. KOA does this through elitism and its pull toward the best solution (the Sun), and GMO through its weighted geometric-mean guidance. That fits this small, 4-dimensional search space, where rounding to integers makes many nearby points score the same. RIME and SBOA settle on the first good plateau early. In MEALPY, SBOA evaluates its population twice per iteration, so under the 1,530-evaluation cap it completes only 25 of its 50 iterations and never reaches its late, exploitation-heavy phases.
9. Limitations: see below.

## Limitations

The members ran their experiments on different machines. KOA ran on Kaggle (4 cores). GMO and RIME ran on Colab (2 cores), and the MGOA report lists the same Python and NumPy versions as those runs. SBOA ran on a local 12-thread laptop with scikit-learn 1.9.1, while the others used 1.6.1. Execution times are therefore only comparable on the same machine.

Each run uses a single hold-out split without cross-validation, which keeps a run at 1,530 forest fits. The results could shift a little with a different split.

Ten runs per algorithm give the Wilcoxon test little power, and more runs might separate the closer algorithms.

## Reproducing

You need Python 3.12 or newer and MEALPY 3.1.0. `OriginalKOA` and `OriginalMGOA` are not in the 3.0.x releases on PyPI, so install MEALPY from GitHub:

```bash
pip install "mealpy @ git+https://github.com/thieu1995/mealpy.git@46b9850bdd6949a992372d03ed280b6302807d8d"
pip install scikit-learn pandas numpy scipy matplotlib
python comparison/compare.py          # rebuilds comparison/results and comparison/figures
```

Each notebook reruns one algorithm. Ten runs take about 1 to 5 hours, depending on the algorithm and the machine. The KOA notebook reads `data/apple_quality.csv` through `algorithms/KOA/shared_setup.py`. The other notebooks expect `apple_quality.csv` in their working folder or in their Kaggle or Colab input.
