# Kepler Optimization Algorithm (KOA): Literature Review

## 1. Original publication

| Item | Detail |
|---|---|
| Title | Kepler optimization algorithm: A new metaheuristic algorithm inspired by Kepler's laws of planetary motion |
| Authors | Mohamed Abdel-Basset, Reda Mohamed, Shaimaa A. Abdel Azeem, Mohammed Jameel, Mohamed Abouhawwash |
| Venue | Knowledge-Based Systems (Elsevier), Volume 268, Article 110454 |
| Year | 2023 |
| DOI | [10.1016/j.knosys.2023.110454](https://doi.org/10.1016/j.knosys.2023.110454) |
| Category | Physics-based metaheuristic, population-based, single-objective, continuous |
| MEALPY class | `mealpy.physics_based.KOA.OriginalKOA` (MEALPY 3.1.0) |

**Citation (APA):**
Abdel-Basset, M., Mohamed, R., Abdel Azeem, S. A., Jameel, M., & Abouhawwash, M. (2023). Kepler optimization algorithm: A new metaheuristic algorithm inspired by Kepler's laws of planetary motion. *Knowledge-Based Systems, 268*, 110454. https://doi.org/10.1016/j.knosys.2023.110454

**BibTeX:**

```bibtex
@article{abdelbasset2023koa,
  title   = {Kepler optimization algorithm: A new metaheuristic algorithm inspired by Kepler's laws of planetary motion},
  author  = {Abdel-Basset, Mohamed and Mohamed, Reda and Abdel Azeem, Shaimaa A. and Jameel, Mohammed and Abouhawwash, Mohamed},
  journal = {Knowledge-Based Systems},
  volume  = {268},
  pages   = {110454},
  year    = {2023},
  doi     = {10.1016/j.knosys.2023.110454}
}
```

## 2. Inspiration and main idea

KOA models the solar system. Every candidate solution is a **planet** and the best solution found so far is the **Sun**. The planets move around the Sun according to:

1. **Kepler's first law:** each orbit is an ellipse with the Sun at one focus. The eccentricity of the ellipse controls how far a planet can move away from the Sun.
2. **Kepler's second law:** a planet moves faster when it is close to the Sun and slower when it is far away. This gives a natural, distance-dependent step size.
3. **Kepler's third law:** the square of the orbital period is proportional to the cube of the semi-major axis (T^2 ∝ a^3). KOA uses this to compute each planet's semi-major axis.
4. **Newton's law of universal gravitation:** the attraction between the Sun and a planet depends on their masses and distance. In KOA, a planet's "mass" is derived from its fitness, so good solutions attract strongly.

Because the Sun is the best solution, the attraction pulls the population toward promising regions (exploitation). The velocity term and the random direction flag let planets leave their current orbit (exploration).

## 3. Mathematical model

Notation: N planets, d dimensions, X_i(t) the position of planet i, X_S the Sun (best-so-far), t the current function evaluation, T_max the evaluation budget, r, r_1..r_4 uniform random numbers in [0, 1].

**Step 1. Initialization (Eq. 3 to 5).**
Planets are sampled uniformly inside the bounds. Each planet also receives an orbital eccentricity e_i = rand in [0, 1] and an orbital period T_i = |randn|. Both stay fixed for the whole run.

**Step 2. Gravitational force (Eq. 6 to 12).**

- Distance to the Sun: R_i(t) = ||X_S(t) - X_i(t)||_2
- Mass of the Sun and planet (minimization, worst = largest fitness in the population):
  M_S = r_2 · (fit_S - worst) / Σ_k (fit_k - worst),  m_i = (fit_i - worst) / Σ_k (fit_k - worst)
- Gravitational parameter, decaying exponentially: μ(t) = μ_0 · exp(-γ · t / T_max)
- Force: F_g,i(t) = e_i · μ(t) · (M̄_S · m̄_i) / (R̄_i^2 + ε) + r_1

The bars denote min-max normalized values (Eq. 24).

**Step 3. Velocity (Eq. 13 to 23).**
The orbital speed follows the vis-viva equation (Eq. 15):

v_i = sqrt( μ(t) · (M_S + m_i) · | 2/R_i - 1/a_i | )

with the semi-major axis from Kepler's third law (Eq. 23):

a_i = r_3 · [ T_i^2 · μ(t) · (M_S + m_i) / (4π^2) ]^(1/3)

The velocity vector V_i has two forms:

- **Near the Sun** (R̄_i ≤ 0.5, Eq. 13a): high speed, built from the planet itself and two random planets X_a, X_b, plus a random jump scaled by (ub - lb). Speed is high to avoid collapsing into the Sun (escape from local optima).
- **Far from the Sun** (R̄_i > 0.5, Eq. 13b): slower motion toward a random planet X_a plus a random jump.

**Step 4. Escaping local optima (Eq. 18).**
A flag F ∈ {+1, -1} chosen with probability 0.5 reverses the search direction.

**Step 5. Position update (Eq. 25).**

X_i(t+1) = X_i(t) + F · V_i(t) + (F_g,i(t) + |r|) · U · (X_S(t) - X_i(t))

U is a random binary mask over the dimensions.

**Step 6. Updating the distance to the Sun (Eq. 26 to 29).**
With probability 0.5 (r > r'), Steps 3 to 5 are replaced by an exploitation move around the mean of the Sun, the current planet, and a random planet:

X_i(t+1) = U_1 · X_i(t) + (1 - U_1) · ( X_m + h · (X_m - X_a) ),  X_m = (X_S + X_i + X_b) / 3

h = 1 / exp(n · randn),  n = (a_2 - 1) · r_4 + 1,  a_2 = -1 - (t mod (T_max / T̄_c)) / (T_max / T̄_c)

a_2 decreases cyclically from -1 to -2, T̄_c times over the run. Step sizes therefore shrink and then grow again, which repeatedly switches between exploitation and exploration.

**Step 7. Elitism (Eq. 30).**
The new position replaces the old one only if it has a better fitness. The Sun is updated to the best planet.

**Control parameters:** T̄_c = 3 (cycles), μ_0 = 0.1, γ = 15, plus N and T_max. The paper recommends these defaults and MEALPY uses the same values.

## 4. How candidate solutions are generated and updated

At every iteration, each planet produces exactly **one** new candidate, either by the gravity/velocity move (Eq. 25) or by the distance-to-Sun move (Eq. 26), chosen at random with equal probability. The candidate is clipped to the bounds and evaluated once. Greedy selection (Eq. 30) keeps the better of the old and new planet. The cost is therefore N evaluations per iteration, plus N for the initial population.

## 5. Exploration and exploitation

| Mechanism | Role |
|---|---|
| Velocity term with random planets X_a, X_b | Exploration: moves use information from random members, not only the best |
| Random jump scaled by (ub - lb) in Eq. 13 | Exploration: large steps across the whole search range |
| Direction flag F (Eq. 18) | Exploration: reverses direction to escape local optima |
| Fast motion near the Sun (2nd law) | Prevents premature collapse onto the best solution |
| Gravitational pull toward X_S (Eq. 25) | Exploitation: attraction to the best solution, stronger for fitter planets |
| Distance update around X_m (Eq. 26) | Exploitation: fine search around the Sun |
| Decaying μ(t) (Eq. 12) | Shifts the balance from exploration to exploitation over time |
| Cyclic a_2 with T̄_c cycles (Eq. 29) | Re-opens exploration periodically, T̄_c times per run |
| Elitism (Eq. 30) | Never loses a better solution |

## 6. Advantages

- Few control parameters (T̄_c, μ_0, γ) with recommended defaults that work on many problems.
- Strong results in the original paper on CEC 2014, CEC 2017, CEC 2020, and CEC 2022 benchmarks and on engineering design problems, compared with many recent and classic optimizers.
- The balance between exploration and exploitation follows the physical model, and a cyclic schedule reduces the risk of getting stuck.
- Elitism per planet, so the best-so-far curve never gets worse.
- One evaluation per planet per iteration, which makes the evaluation budget easy to control and compare.

## 7. Limitations

- KOA is designed for continuous spaces. Integer hyperparameters require rounding. Many different continuous positions decode to the same Random Forest configuration, so some evaluations are spent on configurations already seen.
- Fitness-based masses break down on flat landscapes. When many planets share the same fitness (common with discrete F1-Macro values on a 601-sample validation set), Σ(fit_k - worst) becomes very small and the masses and forces lose meaning.
- μ decays fast. With γ = 15, μ(t) drops below 1% of μ_0 after about 30% of the budget. After that the gravitational term contributes little and the algorithm relies on the random jump and the distance update.
- KOA uses many random coefficients, which makes the behavior harder to analyze and increases run-to-run variance.
- Boundary clipping can push many planets onto the bounds, for example max_depth = 30 or min_samples_leaf = 1.
- No free lunch: benchmark wins do not guarantee better performance on a small, low-dimensional hyperparameter problem.
- Per-iteration overhead (distances, normalization) is negligible here compared with training a Random Forest, but it grows with N and d.

## 8. Suitability for Random Forest hyperparameter optimization

- The search space is small (4 dimensions) but each evaluation is expensive (one Random Forest fit). KOA's elitism and strong pull toward the best solution help when only 1,530 evaluations are allowed.
- The cyclic exploration schedule (T̄_c = 3) gives the method three chances to escape a plateau, which matters because the F1-Macro landscape is step-like.
- The random jump term scaled by (ub - lb) lets KOA test very different configurations, for example small vs. large `n_estimators`, even late in the run.
- Risks: duplicate evaluations after rounding, degenerate masses on flat regions, and early loss of the gravitational term. These risks are discussed again with the experimental results.

## 9. MEALPY implementation verification

| Check | Result |
|---|---|
| Class available | `OriginalKOA` exists in MEALPY 3.1.0 (`mealpy/physics_based/KOA.py`). It is not in the PyPI release 3.0.3; the team must install MEALPY from GitHub commit `46b9850bdd6949a992372d03ed280b6302807d8d`. |
| Parameters | `epoch`, `pop_size`, `tc=3`, `lamda=15` (γ), `mu0=0.1` (μ_0). Defaults match the paper. |
| Equations | The code follows Eq. 4 to 30 and labels each line with its equation number. Eq. 13b uses `(r · ub - lb)`, as in the authors' MATLAB code. |
| Time counter | `t = (epoch - 1) · pop_size + idx`, `T_max = epoch · pop_size`, so t counts function evaluations, as in the original code. |
| Evaluations per iteration | Exactly `pop_size` (one per planet). Total = 30 + 50 × 30 = **1,530**, equal to the shared budget. No iteration adjustment is needed. |
| Elitism | `get_better_agent` (single mode) implements the greedy replacement of Eq. 30. |
| Boundary handling | `correct_solution` clips to [lb, ub] before evaluation. |
| Extra calls | MEALPY's `Problem` class normally calls the objective once to detect the number of objectives. The shared setup disables this probe, so no evaluation is spent outside the search. Our counter confirms 1,530 evaluations per run. |
| Reproducibility | `solve(problem, seed=s)` seeds MEALPY's own NumPy generator. Repeating a seed gives identical results. |
