# KOA: Results, Statistical Summary and Final Test Evaluation

Person 5, Tasks 3 to 5. All numbers come from the CSV files in `results/KOA/` and `results/Baseline/`.
`KOA_Optimization.ipynb` is the copy executed on Kaggle.

## 1. Experimental setup actually used

| Setting | Value |
|---|---|
| Optimizer | `mealpy.physics_based.KOA.OriginalKOA`, MEALPY 3.1.0 (GitHub commit `46b9850`) |
| KOA parameters | `tc = 3`, `lamda (gamma) = 15`, `mu0 = 0.1` (paper defaults) |
| Population / iterations | 30 / 50 |
| Objective-function evaluations | 1,530 per run (30 initial + 50 x 30), verified by counting every call |
| Runs and seeds | 10 runs, seeds 42, 100, 123, 202, 456, 789, 1010, 2024, 3030, 4040 |
| Fitness | 1 - Validation F1-Macro (minimization) |
| Decoding | round to nearest integer, then clip to the shared bounds |
| RF fixed settings | `max_features='sqrt'`, `random_state=42`, `n_jobs=-1` |

Computing environment (Kaggle CPU kernels, recorded in `KOA_environment.csv`):
Python 3.13.18, MEALPY 3.1.0, scikit-learn 1.6.1, NumPy 2.1.3, Pandas 2.3.3,
Linux 6.18 x86_64, Intel Xeon CPU @ 2.20 GHz, 4 logical cores, 31.3 GB RAM.
The 10 runs were executed as 5 parallel Kaggle kernels with 2 seeds each. Every run is fully
determined by its seed, so splitting the runs over kernels does not change any result.
The baseline, best-solution selection and test evaluation were run on the same Kaggle environment.

## 2. Results of the 10 runs

| Run | Seed | Best Fitness | Val. F1-Macro | Val. Accuracy | n_estimators | max_depth | min_samples_split | min_samples_leaf | Time (s) | FE |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 42 | 0.123137 | 0.876863 | 0.876872 | 135 | 22 | 4 | 3 | 992.0 | 1530 |
| 2 | 100 | 0.121464 | 0.878536 | 0.878536 | 111 | 29 | 7 | 1 | 1111.8 | 1530 |
| 3 | 123 | 0.123128 | 0.876872 | 0.876872 | 106 | 18 | 7 | 1 | 865.7 | 1530 |
| 4 | 202 | 0.123128 | 0.876872 | 0.876872 | 112 | 22 | 7 | 1 | 859.7 | 1530 |
| 5 | 456 | 0.121464 | 0.878536 | 0.878536 | 111 | 30 | 7 | 1 | 983.4 | 1530 |
| 6 | 789 | 0.123128 | 0.876872 | 0.876872 | 60 | 29 | 7 | 1 | 820.7 | 1530 |
| 7 | 1010 | 0.121464 | 0.878536 | 0.878536 | 111 | 30 | 7 | 1 | 901.4 | 1530 |
| 8 | 2024 | 0.123131 | 0.876869 | 0.876872 | 103 | 17 | 5 | 2 | 1052.5 | 1530 |
| 9 | 3030 | 0.121464 | 0.878536 | 0.878536 | 111 | 27 | 7 | 1 | 961.3 | 1530 |
| 10 | 4040 | 0.121464 | 0.878536 | 0.878536 | 111 | 27 | 7 | 1 | 917.7 | 1530 |

## 3. Statistical summary

| Measure | Value |
|---|---|
| Best fitness | 0.121464 (Val. F1-Macro 0.878536) |
| Average fitness | 0.122297 |
| Worst fitness | 0.123137 (Val. F1-Macro 0.876863) |
| Standard deviation (ddof = 1) | 0.000878 |
| Average Validation F1-Macro | 0.877703 |
| Average Validation Accuracy | 0.877704 |
| Average execution time | 946.6 s per run (std 91.3 s, range 820.7 to 1111.8 s) |
| Average function evaluations | 1530 |

## 4. Analysis

### Convergence speed

Figures: `results/KOA/KOA_convergence.png`, table `KOA_convergence_speed.csv`.

- The best solution of the random initial population (30 evaluations) has a mean fitness of 0.1345.
  This is already better than the baseline fitness of 0.1398, because some random configurations are better than the hand-picked baseline.
- Most of the improvement happens early. The mean best-so-far fitness over the 10 runs is
  0.1295 after 180 evaluations, 0.1260 after 330, 0.1240 after 630, 0.1230 after 930, and 0.1223 after 1,530.
- On average, a run gets within 0.005 of its final best after 265 evaluations (about iteration 8),
  but needs 936 evaluations to reach its final best value. The last improvements are small refinements.
- Each run improved its best-so-far solution 9 times on average (range 4 to 15).
  The curves are step-shaped with long flat stretches, which is expected: the integer decoding
  maps many continuous positions to the same RF configuration, so many evaluations cannot improve the best value.

### Consistency and stability

- The 10 runs ended in only four distinct fitness values. Five runs (seeds 100, 456, 1010, 3030, 4040)
  reached the same best fitness 0.121464. The other five ended between 0.123128 and 0.123137.
- The gap between the best and the worst run is 0.00167 in F1-Macro, about 1 to 2 correctly classified
  validation samples out of 601. The standard deviation is 0.00088. KOA is very stable on this problem.
- The five best runs agree on the decisive hyperparameters: `n_estimators = 111`, `min_samples_split = 7`,
  `min_samples_leaf = 1`. Only `max_depth` varies (27, 29 or 30). With these settings, trees of depth 27 or more
  are not limited by `max_depth`, so these configurations give the same predictions and the same fitness.
- Across all runs, the optimizer prefers small leaves (`min_samples_leaf = 1` in 8 of 10 runs), deep trees,
  and a medium number of trees (60 to 135). The runs agree on this picture of the search landscape.
- Seeds that stopped at 0.1231 were trapped in a nearby local optimum (different `n_estimators` or `max_depth`).
  KOA's `tc`-controlled restarts toward the Sun did not move them out within 1,530 evaluations.

### Execution time

A run takes 947 s on average. Almost all of this is Random Forest training (1,530 fits with up to 300 trees);
the KOA position update itself is negligible. Time varies with the hyperparameters explored: runs that
spend more evaluations on large `n_estimators` and deep trees are slower (run 2: 1,112 s; run 6: 821 s).

## 5. Final test evaluation (Task 5)

The best KOA solution was selected by Validation F1-Macro only: run 2, seed 100 (the earliest of the
five tied runs). The model was refit on the combined Training and Validation Sets and evaluated once on the untouched Test Set.
The baseline was evaluated in exactly the same way.

| Model | n_estimators | max_depth | min_samples_split | min_samples_leaf | Val. F1-Macro | Val. Accuracy | Test F1-Macro | Test Accuracy |
|---|---|---|---|---|---|---|---|---|
| Baseline RF | 200 | 11 | 5 | 3 | 0.860214 | 0.860233 | 0.863114 | 0.863333 |
| KOA-optimized RF | 111 | 29 | 7 | 1 | 0.878536 | 0.878536 | 0.873163 | 0.873333 |
| Difference | | | | | +0.018322 | +0.018303 | +0.010049 | +0.010000 |

- The KOA-optimized model improves Test F1-Macro and Test Accuracy by about 1 percentage point over the baseline
  (about 6 more correct predictions out of 600 test samples).
- The gain on the Test Set (+1.0 point) is smaller than on the Validation Set (+1.8 points). This is expected:
  the hyperparameters were chosen to maximize Validation F1-Macro, so part of the validation gain is selection bias
  toward that specific validation sample. The test result is the fair estimate of the improvement.
- The main change against the baseline is much deeper trees (`max_depth` 29 instead of 11) with
  `min_samples_leaf = 1`. The baseline constrains the trees too much for this dataset; letting them grow
  and relying on bagging for variance reduction works better.
- The optimized model uses 111 trees instead of 200, so it is also cheaper to train and to use.

## 6. Limitations

- One fixed Train/Validation/Test split. Fitness is measured on 601 validation samples, so differences of about
  0.0017 correspond to one or two samples and may not be meaningful outside this split.
- The RF `random_state` is fixed at 42, so the fitness of a configuration is deterministic, but it depends on that one seed.
- The integer search space is small (251 x 28 x 19 x 10, about 1.3 million configurations), and many configurations
  give the same predictions, which creates large flat regions in the fitness landscape.
- Execution times were measured on shared Kaggle CPU machines, so they can vary slightly between sessions.
