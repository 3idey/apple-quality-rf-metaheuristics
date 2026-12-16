"""
Shared experimental setup for the SBOA notebook.

Data cleaning, the team Train/Validation/Test split, the integer decoding of
MEALPY solutions, the fitness function, the 10-run loop and the result files all
live in this module, so every number in `SBOA_runs_results.csv` comes from the
same code.

Usage:

    import shared_setup as ss
    from mealpy import SBOA

    data = ss.load_shared_data()
    ss.run_baseline(data)
    runs, convergence, best, test, summary = ss.run_experiment(
        "SBOA",
        lambda: SBOA.OriginalSBOA(epoch=ss.MAX_ITERATIONS, pop_size=ss.POP_SIZE),
        data,
    )
"""

from __future__ import annotations

import glob
import os
import platform
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# Harmless joblib/scikit-learn notice that can flood the output during thousands of fits.
import warnings

warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

# ---------------------------------------------------------------------------
# Shared constants (team protocol -- do NOT change individually)
# ---------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_CANDIDATES = [
    os.path.join(PROJECT_DIR, "apple_quality.csv"),                       # Kaggle working folder
    os.path.join(PROJECT_DIR, "..", "apple_quality.csv"),                 # folder one level up
    os.path.join(PROJECT_DIR, "..", "..", "data", "apple_quality.csv"),  # repository root
    os.path.join(PROJECT_DIR, "..", "..", "apple_quality.csv"),
]
DATA_PATH = next((p for p in _DATA_CANDIDATES if os.path.exists(p)), _DATA_CANDIDATES[0])
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

TARGET = "Quality"
ID_COLUMN = "A_id"
FEATURES = ["Size", "Weight", "Sweetness", "Crunchiness", "Juiciness", "Ripeness", "Acidity"]

SPLIT_RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE_OF_REMAINING = 0.17647  # team two-stage 70/15/15 split -> 2800 / 600 / 600

RF_RANDOM_STATE = 42
RF_FIXED_PARAMS = dict(
    max_features="sqrt",
    bootstrap=True,
    criterion="gini",
    class_weight=None,
    random_state=RF_RANDOM_STATE,
    n_jobs=-1,
)
BASELINE_PARAMS = dict(n_estimators=200, max_depth=11, min_samples_split=5, min_samples_leaf=3)

# Search space: name -> (min, max). All integers.
PARAM_NAMES = ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf"]
LOWER_BOUNDS = np.array([50, 3, 2, 1], dtype=float)
UPPER_BOUNDS = np.array([300, 30, 20, 10], dtype=float)

POP_SIZE = 30
MAX_ITERATIONS = 50  # declared schedule, the same iteration limit as the other algorithms
MAX_FE = 1530        # shared budget: 30 initial + 25 effective iterations x 2 x 30
SEEDS = [42, 100, 123, 202, 456, 789, 1010, 2024, 3030, 4040]
EVALS_PER_ITERATION = 2 * POP_SIZE  # SBOA: hunting phase (N) + escaping phase (N)

RUNS_COLUMNS = [
    "Algorithm", "Run", "Seed", "Best Fitness", "Validation F1-Macro", "Validation Accuracy",
    *PARAM_NAMES, "Execution Time", "Function Evaluations",
]
CONVERGENCE_COLUMNS = [
    "Algorithm", "Run", "Seed", "Evaluation Number", "Iteration Number",
    "Current Best Fitness", "Current Best F1-Macro",
]
BEST_COLUMNS = [
    "Algorithm", "Best Run", "Best Seed", "Best Fitness", "Best Validation F1-Macro",
    "Best Validation Accuracy", *PARAM_NAMES,
]
TEST_COLUMNS = ["Algorithm", "Selected Run", "Test Accuracy", "Test F1-Macro", *PARAM_NAMES]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_clean_dataframe(path: str = DATA_PATH, verbose: bool = False) -> pd.DataFrame:
    """Shared cleaning, identical to the team baseline notebook."""
    df = pd.read_csv(path)
    if verbose:
        print("Raw shape:", df.shape)
    df = df.drop(columns=[ID_COLUMN])            # non-predictive identifier
    df = df[df[TARGET].notna()]                  # trailing "Created_by_..." footer row
    df[TARGET] = df[TARGET].astype("string").str.strip().str.lower().map({"good": 1, "bad": 0})
    df["Acidity"] = pd.to_numeric(df["Acidity"], errors="coerce")
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)
    assert df[TARGET].isin([0, 1]).all(), "target must be binary 0/1"
    if verbose:
        print("Clean shape:", df.shape)
    return df


@dataclass
class SharedData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def find_split_file():
    """The team's split_indices.csv, if it is available anywhere obvious."""
    candidates = [
        os.path.join(PROJECT_DIR, "split_indices.csv"),
        os.path.join(PROJECT_DIR, "..", "split_indices.csv"),
        os.path.join(PROJECT_DIR, "..", "..", "split_indices.csv"),
        os.path.join(PROJECT_DIR, "..", "..", "data", "split_indices.csv"),
    ]
    if os.path.exists("/kaggle/input"):
        candidates += sorted(glob.glob("/kaggle/input/**/split_indices.csv", recursive=True))
    return next((c for c in candidates if os.path.exists(c)), None)


def make_split(df: pd.DataFrame):
    """Team split: 15% Test, then 0.17647 of the rest for Validation -> 2800 / 600 / 600."""
    X, y = df[FEATURES], df[TARGET]
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_RANDOM_STATE, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=VAL_SIZE_OF_REMAINING,
        random_state=SPLIT_RANDOM_STATE, stratify=y_rest)
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_shared_data(path: str = DATA_PATH) -> SharedData:
    """Cleaned data plus the team's stratified 70/15/15 split (random_state=42).

    If the team's `split_indices.csv` is available, its membership is checked
    against the split rebuilt here; a mismatch raises an error instead of quietly
    comparing algorithms on different samples.
    """
    df = load_clean_dataframe(path)
    X_train, X_val, X_test, y_train, y_val, y_test = make_split(df)

    split_file = find_split_file()
    if split_file is None:
        print("Split file not found; using the rebuilt 70/15/15 split (random_state=42).")
    else:
        shared = pd.read_csv(split_file).rename(columns={"set": "split"})
        shared["split"] = shared["split"].astype(str).str.strip().str.title()
        for name, index in [("Train", X_train.index), ("Validation", X_val.index), ("Test", X_test.index)]:
            saved = set(shared.loc[shared["split"] == name, "row_index"].astype(int))
            if saved != set(index):
                raise AssertionError(
                    f"{split_file}: {name} rows differ from the team split "
                    f"({len(saved ^ set(index))} mismatches)")
        print("Split file checked:", split_file, "-> identical membership")

    sizes = (len(y_train), len(y_val), len(y_test))
    assert sizes == (2800, 600, 600), f"unexpected split sizes {sizes}"
    assert not (set(X_train.index) & set(X_val.index))
    assert not (set(X_train.index) & set(X_test.index))
    assert not (set(X_val.index) & set(X_test.index))
    return SharedData(X_train, X_val, X_test, y_train, y_val, y_test)


# ---------------------------------------------------------------------------
# Decoding, model, fitness
# ---------------------------------------------------------------------------
def decode_solution(x) -> dict:
    """Shared conversion: round to the nearest integer, then clip to the bounds."""
    x = np.clip(np.rint(np.asarray(x, dtype=float)), LOWER_BOUNDS, UPPER_BOUNDS).astype(int)
    return {name: int(v) for name, v in zip(PARAM_NAMES, x)}


def build_rf(params: dict) -> RandomForestClassifier:
    return RandomForestClassifier(**params, **RF_FIXED_PARAMS)


def evaluate_params(params: dict, X_fit, y_fit, X_eval, y_eval) -> tuple[float, float]:
    """Train on (X_fit, y_fit), return (F1-Macro, Accuracy) on (X_eval, y_eval)."""
    model = build_rf(params).fit(X_fit, y_fit)
    pred = model.predict(X_eval)
    return f1_score(y_eval, pred, average="macro"), accuracy_score(y_eval, pred)


def iteration_of(eval_number: int, pop_size: int = POP_SIZE) -> int:
    """SBOA evaluates the population once to initialize, then 2 x pop_size per iteration."""
    ev = int(eval_number)
    return 0 if ev <= pop_size else (ev - pop_size - 1) // (2 * pop_size) + 1


class TrackedObjective:
    """Fitness = 1 - Validation F1-Macro, with evaluation counting and best-so-far history."""

    def __init__(self, data: SharedData, max_fe: int = MAX_FE):
        self.data = data
        self.max_fe = max_fe
        self.n_evals = 0
        self.best_fitness = np.inf
        self.best_f1 = np.nan
        self.best_acc = np.nan
        self.best_params = None
        self.history = []  # (eval_no, best_fitness, best_f1)

    def __call__(self, solution) -> float:
        if self.n_evals >= self.max_fe:
            raise RuntimeError(f"evaluation budget exhausted ({self.n_evals}/{self.max_fe})")
        params = decode_solution(solution)
        f1, acc = evaluate_params(params, self.data.X_train, self.data.y_train,
                                  self.data.X_val, self.data.y_val)
        fitness = 1.0 - f1
        self.n_evals += 1
        if fitness < self.best_fitness:  # strict: the first solution found keeps ties
            self.best_fitness, self.best_f1, self.best_acc, self.best_params = fitness, f1, acc, params
        self.history.append((self.n_evals, self.best_fitness, self.best_f1))
        return fitness


def make_problem(objective: TrackedObjective):
    """MEALPY problem: continuous 4-D box, minimization of 1 - Validation F1.

    MEALPY's `Problem` only probes the objective when `n_objs` is read; `get_target`
    uses `obj_weights` directly, so no extra RF fit is spent outside the budget.
    """
    from mealpy import FloatVar, Problem

    bounds = FloatVar(lb=LOWER_BOUNDS.tolist(), ub=UPPER_BOUNDS.tolist(), name="rf_hyperparameters")
    return Problem(bounds=bounds, minmax="min", obj_func=objective,
                   name="RF_SBOA_validation_f1", log_to=None)


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------
def run_single(algo_name: str, model_factory, data: SharedData, seed: int, run: int,
               max_fe: int = MAX_FE):
    """One independent run: fresh objective, fresh problem, fresh optimizer."""
    from mealpy import Termination

    objective = TrackedObjective(data, max_fe=max_fe)
    problem = make_problem(objective)
    model = model_factory()

    start = time.perf_counter()
    model.solve(problem, seed=seed, termination=Termination(max_fe=max_fe, log_to=None))
    elapsed = time.perf_counter() - start

    # The budget must be spent exactly, and MEALPY's best must be the best we recorded.
    assert objective.n_evals == max_fe, f"seed {seed}: {objective.n_evals} evaluations, expected {max_fe}"
    assert abs(float(model.g_best.target.fitness) - objective.best_fitness) < 1e-12, \
        f"seed {seed}: MEALPY best and tracked best differ"

    row = {
        "Algorithm": algo_name, "Run": run, "Seed": seed,
        "Best Fitness": round(float(objective.best_fitness), 10),
        "Validation F1-Macro": round(float(objective.best_f1), 10),
        "Validation Accuracy": round(float(objective.best_acc), 10),
        **objective.best_params,
        "Execution Time": round(float(elapsed), 4),
        "Function Evaluations": int(objective.n_evals),
    }
    conv = pd.DataFrame(objective.history,
                        columns=["Evaluation Number", "Current Best Fitness", "Current Best F1-Macro"])
    conv.insert(0, "Iteration Number", conv["Evaluation Number"].map(iteration_of))
    conv.insert(0, "Seed", seed)
    conv.insert(0, "Run", run)
    conv.insert(0, "Algorithm", algo_name)
    return row, conv[CONVERGENCE_COLUMNS]


def run_experiment(algo_name: str, model_factory, data: SharedData, seeds=SEEDS,
                   out_dir: str | None = None, verbose: bool = True, resume: bool = True,
                   max_fe: int = MAX_FE):
    """Run all seeds, save the result files, return the DataFrames.

    With resume=True, runs already saved in the CSV files are loaded instead of
    re-run (useful if a long experiment is interrupted). Results are identical
    because every run is fully determined by its seed.
    """
    out_dir = out_dir or RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    runs_path = os.path.join(out_dir, f"{algo_name}_runs_results.csv")
    conv_path = os.path.join(out_dir, f"{algo_name}_convergence_history.csv")

    rows, convs, done = [], [], set()
    if resume and os.path.exists(runs_path) and os.path.exists(conv_path):
        prev_runs, prev_conv = pd.read_csv(runs_path), pd.read_csv(conv_path)
        for _, r in prev_runs.iterrows():
            if int(r["Seed"]) in seeds:
                done.add(int(r["Seed"]))
                rows.append(r.to_dict())
                convs.append(prev_conv[prev_conv["Seed"] == r["Seed"]])
        if done and verbose:
            print(f"[{algo_name}] resuming: {len(done)} run(s) already saved -> {sorted(done)}")

    for run, seed in enumerate(seeds, start=1):
        if seed in done:
            continue
        row, conv = run_single(algo_name, model_factory, data, seed, run, max_fe=max_fe)
        rows.append(row)
        convs.append(conv)
        if verbose:
            print(f"[{algo_name}] run {run:2d} seed {seed:4d} | fitness {row['Best Fitness']:.6f} "
                  f"| F1 {row['Validation F1-Macro']:.4f} | Acc {row['Validation Accuracy']:.4f} "
                  f"| FE {row['Function Evaluations']} | {row['Execution Time']:.1f}s", flush=True)
        # save progressively so a crash does not lose finished runs
        pd.DataFrame(rows, columns=RUNS_COLUMNS).sort_values("Run").to_csv(runs_path, index=False)
        pd.concat(convs, ignore_index=True)[CONVERGENCE_COLUMNS].sort_values(
            ["Run", "Evaluation Number"]).to_csv(conv_path, index=False)

    runs = pd.DataFrame(rows, columns=RUNS_COLUMNS).sort_values("Run").reset_index(drop=True)
    convergence = pd.concat(convs, ignore_index=True)[CONVERGENCE_COLUMNS].sort_values(
        ["Run", "Evaluation Number"]).reset_index(drop=True)
    runs.to_csv(runs_path, index=False)
    convergence.to_csv(conv_path, index=False)

    best = select_best(runs)
    best.to_csv(os.path.join(out_dir, f"{algo_name}_best_solution.csv"), index=False)
    test = final_test_evaluation(best, data)
    test.to_csv(os.path.join(out_dir, f"{algo_name}_test_results.csv"), index=False)
    summary = summarize_runs(runs)
    summary.to_csv(os.path.join(out_dir, f"{algo_name}_statistical_summary.csv"), index=False)
    return runs, convergence, best, test, summary


def select_best(runs: pd.DataFrame) -> pd.DataFrame:
    """Best run = lowest fitness = highest Validation F1-Macro. Ties: earliest run."""
    r = runs.sort_values(["Best Fitness", "Run"]).iloc[0]
    return pd.DataFrame([{
        "Algorithm": r["Algorithm"], "Best Run": int(r["Run"]), "Best Seed": int(r["Seed"]),
        "Best Fitness": r["Best Fitness"], "Best Validation F1-Macro": r["Validation F1-Macro"],
        "Best Validation Accuracy": r["Validation Accuracy"],
        **{p: int(r[p]) for p in PARAM_NAMES},
    }], columns=BEST_COLUMNS)


def final_test_evaluation(best: pd.DataFrame, data: SharedData) -> pd.DataFrame:
    """Refit on Train + Validation, evaluate once on the untouched Test set."""
    b = best.iloc[0]
    params = {p: int(b[p]) for p in PARAM_NAMES}
    X_fit = pd.concat([data.X_train, data.X_val])
    y_fit = pd.concat([data.y_train, data.y_val])
    f1, acc = evaluate_params(params, X_fit, y_fit, data.X_test, data.y_test)
    return pd.DataFrame([{"Algorithm": b["Algorithm"], "Selected Run": int(b["Best Run"]),
                          "Test Accuracy": round(acc, 10), "Test F1-Macro": round(f1, 10),
                          **params}], columns=TEST_COLUMNS)


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    fit = runs["Best Fitness"]
    return pd.DataFrame([{
        "Algorithm": runs["Algorithm"].iloc[0],
        "Best": fit.min(), "Average": fit.mean(), "Worst": fit.max(), "Std": fit.std(ddof=1),
        "Average Validation F1-Macro": runs["Validation F1-Macro"].mean(),
        "Average Validation Accuracy": runs["Validation Accuracy"].mean(),
        "Average Execution Time": runs["Execution Time"].mean(),
        "Average Function Evaluations": runs["Function Evaluations"].mean(),
    }])


# ---------------------------------------------------------------------------
# Convergence and stability tables
# ---------------------------------------------------------------------------
def convergence_analysis(convergence: pd.DataFrame) -> pd.DataFrame:
    """Per run: initial/final fitness, evaluations to 50/90/100% of the improvement, plateaus."""
    rows = []
    for run, g in convergence.groupby("Run"):
        fit = g.sort_values("Evaluation Number")["Current Best Fitness"].to_numpy(dtype=float)
        gain = fit[0] - fit[-1]

        def evals_to(frac):
            if gain <= 0:
                return 1
            return int(np.argmax(fit <= fit[0] - frac * gain + 1e-12)) + 1

        plateau = best_plateau = 0
        for same in np.diff(fit) == 0:
            plateau = plateau + 1 if same else 0
            best_plateau = max(best_plateau, plateau)
        n = len(fit)
        rows.append({
            "Run": int(run),
            "Initial Best Fitness": fit[0], "Final Best Fitness": fit[-1],
            "Evals to 50% of improvement": evals_to(0.5),
            "Evals to 90% of improvement": evals_to(0.9),
            "Evals to 100% (last improvement)": evals_to(1.0),
            "Number of improvements": int((np.diff(fit) < 0).sum()),
            "Longest plateau (evals)": best_plateau,
            "Fitness at 25% of budget": fit[int(0.25 * n) - 1],
            "Fitness at 50% of budget": fit[int(0.50 * n) - 1],
            "Fitness at 75% of budget": fit[int(0.75 * n) - 1],
            "Fitness at 100% of budget": fit[n - 1],
        })
    return pd.DataFrame(rows)


def convergence_summary(convergence: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of the best-so-far fitness at every evaluation."""
    fit = convergence.pivot_table(index="Evaluation Number", columns="Run", values="Current Best Fitness")
    f1 = convergence.pivot_table(index="Evaluation Number", columns="Run", values="Current Best F1-Macro")
    return pd.DataFrame({
        "Evaluation Number": fit.index,
        "Mean_Fitness": fit.mean(axis=1).to_numpy(),
        "Std_Fitness": fit.std(axis=1, ddof=1).to_numpy(),
        "Mean_F1": f1.mean(axis=1).to_numpy(),
    })


def stability_analysis(runs: pd.DataFrame) -> pd.DataFrame:
    """Run-to-run spread of the final fitness."""
    fit = runs["Best Fitness"].to_numpy(dtype=float)
    mean, std = fit.mean(), fit.std(ddof=1)
    return pd.DataFrame([{
        "Mean": mean, "Std": std, "Min": fit.min(), "Max": fit.max(),
        "Range": fit.max() - fit.min(),
        "IQR": np.percentile(fit, 75) - np.percentile(fit, 25),
        "CV (Std/Mean)": std / mean,
        "Runs within 0.001 of best": int((fit <= fit.min() + 0.001).sum()),
        "Runs within 0.0001 of best": int((fit <= fit.min() + 0.0001).sum()),
    }])


def vs_baseline(baseline: pd.DataFrame, best: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Side-by-side comparison, both models refit on Train + Validation before Test."""
    b, s, t = baseline.iloc[0], best.iloc[0], test.iloc[0]
    rows = [
        ("Validation F1-Macro", b["Validation F1-Macro"], s["Best Validation F1-Macro"]),
        ("Validation Accuracy", b["Validation Accuracy"], s["Best Validation Accuracy"]),
        ("Test F1-Macro", b["Test F1-Macro"], t["Test F1-Macro"]),
        ("Test Accuracy", b["Test Accuracy"], t["Test Accuracy"]),
    ]
    return pd.DataFrame([
        {"Metric": name, "Baseline RF": base, f"{s['Algorithm']} (best solution)": opt,
         f"Difference ({s['Algorithm']} - Baseline)": opt - base}
        for name, base, opt in rows
    ])


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------
def run_baseline(data: SharedData, out_dir: str | None = None) -> pd.DataFrame:
    out_dir = out_dir or RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    start = time.perf_counter()
    val_f1, val_acc = evaluate_params(BASELINE_PARAMS, data.X_train, data.y_train,
                                      data.X_val, data.y_val)
    elapsed = time.perf_counter() - start
    X_fit = pd.concat([data.X_train, data.X_val])
    y_fit = pd.concat([data.y_train, data.y_val])
    test_f1, test_acc = evaluate_params(BASELINE_PARAMS, X_fit, y_fit, data.X_test, data.y_test)
    res = pd.DataFrame([{
        "Algorithm": "Baseline RF", **BASELINE_PARAMS,
        "Validation F1-Macro": round(val_f1, 6), "Validation Accuracy": round(val_acc, 6),
        "Fitness": round(1 - val_f1, 6), "Execution Time": round(elapsed, 4),
        "Test F1-Macro": round(test_f1, 6), "Test Accuracy": round(test_acc, 6),
    }])
    res.to_csv(os.path.join(out_dir, "Baseline_results.csv"), index=False)
    return res


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
def environment_info() -> pd.DataFrame:
    import mealpy
    import sklearn

    info = {
        "Python": platform.python_version(),
        "MEALPY": mealpy.__version__,
        "scikit-learn": sklearn.__version__,
        "NumPy": np.__version__,
        "Pandas": pd.__version__,
        "OS": platform.platform(),
        "CPU": _cpu_name(),
        "CPU cores": os.cpu_count(),
        "RAM_GB": _ram_gb(),
    }
    return pd.DataFrame(list(info.items()), columns=["Item", "Value"]).set_index("Item").T


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _ram_gb():
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 1)
    except (ValueError, OSError, AttributeError):
        return "unknown"
