# Metaheuristic hyperparameter tuning of Random Forest on Apple Quality

This is a Soft Computing team project. Six recent metaheuristics from the [MEALPY](https://github.com/thieu1995/mealpy) library tune the same four Random Forest hyperparameters on the same dataset, with the same evaluation budget. We compare them with descriptive statistics, convergence analysis, and pairwise Wilcoxon signed-rank tests with Holm correction.

| Member | Algorithm | MEALPY class | Folder |
|---|---|---|---|
| Person 1 | Secretary Bird Optimization Algorithm (SBOA) | `OriginalSBOA` | [algorithms/SBOA](algorithms/SBOA) |
| Person 2 | Market Game Optimization Algorithm (MGOA) | `OriginalMGOA` | [algorithms/MGOA](algorithms/MGOA) |
| Person 3 | Crayfish Optimization Algorithm (CrayfishOA) | `OriginalCrayfishOA` | [algorithms/CrayfishOA](algorithms/CrayfishOA) |
| Person 4 | Geometric Mean Optimizer (GMO) | `OriginalGMO` | [algorithms/GMO](algorithms/GMO) |
| Person 5 | Kepler Optimization Algorithm (KOA) | `OriginalKOA` | [algorithms/KOA](algorithms/KOA) |
| Additional | RIME optimizer (RIME) | `OriginalRIME` | [algorithms/RIME](algorithms/RIME) |

The comparison of all six algorithms (Task 6) is in [comparison](comparison).

Slides: [3idey.github.io/apple-quality-rf-metaheuristics](https://3idey.github.io/apple-quality-rf-metaheuristics/) (source in [presentation](presentation), rebuilt with `python presentation/build.py`).

## Main findings

Every algorithm improved Validation F1-Macro over the default Random Forest, by 0.013 to 0.020. On the Test set, five of them also beat their baseline, by 0.0017 to 0.0100 in F1-Macro. CrayfishOA did not: its best model scored 0.0017 below its baseline on Test.

GMO found the best single solution: run 6 (seed 789) reached a fitness of 0.119801, which is a Validation F1-Macro of 0.8802. KOA had the best average fitness (0.122297) and the lowest standard deviation (0.000878), with all 10 runs finishing between 0.1215 and 0.1231. KOA also scored highest on the Test set, with F1-Macro 0.8732 and Accuracy 0.8733. CrayfishOA had the worst average (0.126508).

CrayfishOA converged fastest, reaching 90% of its total improvement after about 220 evaluations, followed by RIME and SBOA. All three stopped at worse values than KOA and GMO, which kept improving later in the budget. CrayfishOA and SBOA had the shortest run times, although the members used different machines.

The Friedman test found a difference among the six algorithms (p = 0.0001). KOA had the best mean rank (1.75) and CrayfishOA the worst (5.25). After Holm correction, three pairs are significant: KOA vs SBOA, KOA vs CrayfishOA and GMO vs CrayfishOA. The tests do not separate any other pair, so the smaller gaps between the other algorithms are not evidence that one is better.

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

| | Notebook or code | Report |
|---|---|---|
| SBOA | `SBOA_Algorithm.ipynb` | `SBOA_Report.docx` |
| MGOA | `MGOA_Algorithm.ipynb` | `MGOA_Report.docx` |
| CrayfishOA | `notebook/CrayfishOA_RF_Optimization.ipynb`, `src/` (runner and shared code), `raw_runs/` (per-run logs) | `report/Person3_CrayfishOA_Report.docx`, `README.md` |
| GMO | `GMO_Random_Forest.ipynb` | `GMO_Report.docx` |
| KOA | `KOA_Optimization.ipynb` and `shared_setup.py` | `report/KOA_Literature_Review.md`, `report/KOA_Results_Analysis.md` |
| RIME | `RIME_Algorithm.ipynb` | `RIME_Results_Report.docx` |

## Results

`comparison/compare.py` produces every number below and saves it in `comparison/results/`.

### Table 1: baseline vs the best solution of each algorithm

| Algorithm | Run | Seed | n_estimators | max_depth | min_samples_split | min_samples_leaf | Val F1 | Val Acc | Test F1 | Test Acc | Baseline Test F1 | Test F1 gain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SBOA | 2 | 100 | 195 | 15 | 3 | 1 | 0.8783 | 0.8783 | 0.8682 | 0.8683 | 0.8665 | +0.0017 |
| MGOA | 1 | 42 | 199 | 15 | 3 | 1 | 0.8783 | 0.8783 | 0.8682 | 0.8683 | 0.8665 | +0.0017 |
| CrayfishOA | 1 | 42 | 62 | 22 | 2 | 2 | 0.8750 | 0.8750 | 0.8648 | 0.8650 | 0.8665 | -0.0017 |
| GMO | 6 | 789 | 98 | 22 | 7 | 1 | 0.8802 | 0.8802 | 0.8699 | 0.8700 | 0.8631 | +0.0067 |
| KOA | 2 | 100 | 111 | 29 | 7 | 1 | 0.8785 | 0.8785 | 0.8732 | 0.8733 | 0.8631 | +0.0100 |
| RIME | 1 | 42 | 195 | 15 | 3 | 1 | 0.8783 | 0.8783 | 0.8682 | 0.8683 | 0.8665 | +0.0017 |

SBOA, MGOA and RIME all landed on about 195 trees with depth 15, split 3 and leaf 1, so they share the same test score. GMO and KOA chose fewer, deeper trees with `min_samples_split=7`. CrayfishOA's best model (62 trees, split 2, leaf 2) gained 8 apples on Validation but lost 1 on Test, so its validation gain did not carry over.

### Table 2: overall performance over 10 runs

| Algorithm | Best fitness | Average fitness | Worst fitness | Std | Avg Val F1 | Avg Val Acc | Avg time (s) | Rank (average) |
|---|---|---|---|---|---|---|---|---|
| SBOA | 0.121683 | 0.124176 | 0.125017 | 0.001413 | 0.8758 | 0.8758 | 316 | 4 |
| MGOA | 0.121683 | 0.123843 | 0.125017 | 0.001576 | 0.8762 | 0.8762 | 1651 | 3 |
| CrayfishOA | 0.125000 | 0.126508 | 0.130006 | 0.001834 | 0.8735 | 0.8735 | 289 | 6 |
| GMO | **0.119801** | 0.122800 | 0.126484 | 0.001894 | 0.8772 | 0.8772 | 1377 | 2 |
| KOA | 0.121464 | **0.122297** | **0.123137** | **0.000878** | **0.8777** | **0.8777** | 947 | **1** |
| RIME | 0.121683 | 0.125011 | 0.130006 | 0.002830 | 0.8750 | 0.8750 | 1399 | 5 |

Fitness is 1 minus Validation F1-Macro, so lower is better. Std is the sample standard deviation (ddof = 1) of the 10 final fitness values.

### Table 3: pairwise Wilcoxon signed-rank tests on Validation F1-Macro

Runs are paired by seed and the test is two-sided. Ties (zero differences) are dropped with `zero_method="wilcox"`. Values are rounded to 6 decimals first, because SBOA's results file stores fewer decimals than the others. Holm correction covers all 15 comparisons at alpha = 0.05. "Wins A" counts the seeds where the first algorithm had the higher Validation F1.

| Pair | Wins A | Wins B | Ties | W statistic | Raw p | Holm p | Significant |
|---|---|---|---|---|---|---|---|
| SBOA vs MGOA | 4 | 5 | 1 | 17.5 | 0.5859 | 1.0000 | No |
| SBOA vs CrayfishOA | 6 | 2 | 2 | 3.0 | 0.0391 | 0.3125 | No |
| SBOA vs GMO | 2 | 8 | 0 | 13.0 | 0.1602 | 0.8203 | No |
| SBOA vs KOA | 0 | 10 | 0 | 0.0 | 0.0020 | **0.0293** | **Yes** |
| SBOA vs RIME | 5 | 3 | 2 | 11.5 | 0.4062 | 1.0000 | No |
| MGOA vs CrayfishOA | 9 | 1 | 0 | 2.0 | 0.0059 | 0.0703 | No |
| MGOA vs GMO | 2 | 8 | 0 | 9.0 | 0.0645 | 0.4512 | No |
| MGOA vs KOA | 2 | 8 | 0 | 5.0 | 0.0176 | 0.1758 | No |
| MGOA vs RIME | 4 | 4 | 2 | 14.0 | 0.6406 | 1.0000 | No |
| CrayfishOA vs GMO | 0 | 10 | 0 | 0.0 | 0.0020 | **0.0293** | **Yes** |
| CrayfishOA vs KOA | 0 | 10 | 0 | 0.0 | 0.0020 | **0.0293** | **Yes** |
| CrayfishOA vs RIME | 3 | 6 | 1 | 9.5 | 0.1367 | 0.8203 | No |
| GMO vs KOA | 3 | 6 | 1 | 16.0 | 0.4766 | 1.0000 | No |
| GMO vs RIME | 9 | 1 | 0 | 4.0 | 0.0137 | 0.1504 | No |
| KOA vs RIME | 8 | 2 | 0 | 5.0 | 0.0195 | 0.1758 | No |

Three pairs survive Holm correction, and in each one the winner had the higher Validation F1 on all 10 seeds: KOA beat SBOA, and both KOA and GMO beat CrayfishOA. Five more pairs have raw p-values below 0.05 (SBOA vs CrayfishOA, MGOA vs CrayfishOA, MGOA vs KOA, GMO vs RIME, KOA vs RIME), but they lose significance after correction, so they are trends. GMO and KOA, the two strongest algorithms, are statistically tied (p = 0.48).

A secondary analysis on Validation Accuracy (`comparison/results/secondary_wilcoxon_holm_accuracy.csv`) finds the same three significant pairs (Holm p = 0.0293 each).

As an extra check, a Friedman test over the 10 seeds gives chi2 = 25.57 and p = 0.0001. Mean ranks (1 = best) are KOA 1.75, GMO 2.15, MGOA 3.65, SBOA 4.05, RIME 4.15 and CrayfishOA 5.25.

### Convergence

The table gives the mean number of evaluations each algorithm needed to reach 50%, 90% and 100% of a run's total improvement. The SBOA, RIME and MGOA notebooks use this definition, and the script applies it to every algorithm in the same way.

| Algorithm | 50% | 90% | 100% (last improvement) |
|---|---|---|---|
| SBOA | 31.4 | 365.8 | 796.9 |
| MGOA | 43.4 | 755.3 | 1172.7 |
| CrayfishOA | 22.4 | 218.3 | 610.9 |
| GMO | 96.7 | 753.6 | 1029.5 |
| KOA | 65.8 | 542.0 | 935.7 |
| RIME | 27.5 | 328.2 | 676.5 |

Mean best-so-far fitness at checkpoints:

| Evaluation | SBOA | MGOA | CrayfishOA | GMO | KOA | RIME |
|---|---|---|---|---|---|---|
| 30 | 0.13503 | 0.13503 | 0.13503 | 0.13445 | 0.13445 | 0.13503 |
| 330 | 0.12634 | 0.12968 | 0.12818 | 0.12796 | 0.12596 | 0.12735 |
| 630 | 0.12534 | 0.12785 | 0.12701 | 0.12513 | 0.12396 | 0.12568 |
| 930 | 0.12484 | 0.12601 | 0.12651 | 0.12463 | 0.12296 | 0.12551 |
| 1530 | 0.12418 | 0.12384 | 0.12651 | 0.12280 | 0.12230 | 0.12501 |

CrayfishOA, RIME and SBOA improve quickly and then stall, which looks like premature convergence. CrayfishOA's mean does not change after evaluation 930, and its last improvement comes at about 611 evaluations on average. According to its member's bound diagnostics (`algorithms/CrayfishOA/results/CrayfishOA_bound_diagnostics.csv`), 42.5% of its evaluations on average were the same lower-bound corner (50 trees, depth 3, split 2, leaf 1), so much of its budget was spent on one configuration. KOA leads from about evaluation 330 and keeps improving. MGOA is the slowest in the middle of the search, with the worst mean from evaluation 330 to 630, but its last improvement comes latest (1,173 evaluations on average) and it finishes ahead of SBOA, RIME and CrayfishOA. GMO needs the most evaluations to reach 50% of its improvement. It keeps finding better solutions until the budget runs out, and it produced the best single solution.

### Figures

| | |
|---|---|
| ![Convergence](comparison/figures/fig1_convergence_curves.png) | ![Boxplot](comparison/figures/fig2_fitness_boxplot.png) |
| ![Time](comparison/figures/fig3_execution_time.png) | ![Validation F1](comparison/figures/fig4_validation_f1.png) |
| ![Test](comparison/figures/fig5_test_accuracy_f1.png) | |

## Answers to the report questions

1. Best solution: GMO, with fitness 0.119801 (Validation F1-Macro 0.8802).
2. Best average performance: KOA (average fitness 0.122297), with GMO close behind (0.122800).
3. Most stable: KOA, with std 0.000878 and a range of 0.0017. RIME was the least stable (std 0.002830, with one run at 0.1300).
4. Fastest convergence: CrayfishOA, then RIME and SBOA, measured by evaluations to 50% and 90% of improvement. All three ended at worse final values.
5. Least execution time: CrayfishOA (289 s per run on average), then SBOA (316 s). Both ran on local laptops, while most of the others ran on Colab.
6. Statistical significance: after Holm correction, KOA vs SBOA, KOA vs CrayfishOA and GMO vs CrayfishOA are significant. The other 12 pairs are not.
7. Did optimization improve the baseline? On Validation, yes for all six (+0.013 to +0.020 F1-Macro). On Test, five of the six improved (+0.0017 to +0.0100), while CrayfishOA scored 0.0017 below its baseline.
8. Why might one algorithm do better? KOA and GMO keep exploiting late in the search. KOA does this through elitism and its pull toward the best solution (the Sun), and GMO through its weighted geometric-mean guidance. That fits this small, 4-dimensional search space, where rounding to integers makes many nearby points score the same. RIME, SBOA and CrayfishOA settle on the first good plateau early. In MEALPY, SBOA evaluates its population twice per iteration, so under the 1,530-evaluation cap it completes only 25 of its 50 iterations and never reaches its late, exploitation-heavy phases. CrayfishOA's update clips many candidates to the lower bound of every hyperparameter, so a large share of its evaluations repeat one weak configuration.
9. Limitations: see below.

## Limitations

The members ran their experiments on different machines. KOA ran on Kaggle (4 cores). GMO, RIME and MGOA ran on Colab (2 cores). SBOA ran on a 12-thread laptop with scikit-learn 1.9.1, and CrayfishOA on an 8-thread laptop with scikit-learn 1.10.0, while the others used 1.6.1. Execution times are therefore only comparable on the same machine.

Each run uses a single hold-out split without cross-validation, which keeps a run at 1,530 forest fits. The results could shift a little with a different split.

Ten runs per algorithm give the Wilcoxon test little power, and more runs might separate the closer algorithms. With six algorithms, Holm correction covers 15 comparisons, which makes it harder for any single pair to reach significance.

## Reproducing

You need Python 3.12 or newer and MEALPY 3.1.0. `OriginalKOA`, `OriginalMGOA` and `OriginalCrayfishOA` are not in the 3.0.x releases on PyPI, so install MEALPY from GitHub:

```bash
pip install "mealpy @ git+https://github.com/thieu1995/mealpy.git@46b9850bdd6949a992372d03ed280b6302807d8d"
pip install scikit-learn pandas numpy scipy matplotlib
python comparison/compare.py          # rebuilds comparison/results and comparison/figures
```

Each notebook reruns one algorithm. Ten runs take about 1 to 5 hours, depending on the algorithm and the machine. The KOA notebook reads `data/apple_quality.csv` through `algorithms/KOA/shared_setup.py`, and the CrayfishOA code reads it through `algorithms/CrayfishOA/src/crayfish_lib.py` (run `src/run_experiments.py`, then the notebook). The other notebooks expect `apple_quality.csv` in their working folder or in their Kaggle or Colab input.
