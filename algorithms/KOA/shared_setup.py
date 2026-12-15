"""
Shared experimental setup for the five-algorithm comparison
(SBOA, MGOA, RIME, GMO, KOA) on Random Forest hyperparameter tuning.

The KOA notebook imports the dataset cleaning, the split, the decoding
function and the fitness function from this file, so every run and the
baseline use exactly the same code.

Usage in an algorithm notebook:

    from mealpy import KOA
    import shared_setup as ss

    data = ss.load_shared_data()
    ss.run_experiment(
        algo_name="KOA",
        model_factory=lambda: KOA.OriginalKOA(epoch=ss.MAX_ITERATIONS, pop_size=ss.POP_SIZE),
        data=data,
    )
"""

from __future__ import annotations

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
# We never change the scikit-learn global config, so there is nothing to propagate.
import warnings

warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

# ---------------------------------------------------------------------------
# Shared constants (do NOT change individually)
# ---------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
# The dataset sits next to this file on Kaggle and in data/ at the repository root.
DATA_PATH = os.path.join(PROJECT_DIR, "apple_quality.csv")
if not os.path.exists(DATA_PATH):
    DATA_PATH = os.path.join(PROJECT_DIR, "..", "..", "data", "apple_quality.csv")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
SPLIT_FILE = os.path.join(RESULTS_DIR, "shared", "shared_split_indices.csv")

TARGET = "Quality"
ID_COLUMN = "A_id"
FEATURES = ["Size", "Weight", "Sweetness", "Crunchiness", "Juiciness", "Ripeness", "Acidity"]

SPLIT_RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE_OF_REMAINING = 0.1765  # same value as the team baseline notebook (~0.17647)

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
MAX_ITERATIONS = 50
MAX_FE = 1530  # 30 initial + 50 x 30
SEEDS = [42, 100, 123, 202, 456, 789, 1010, 2024, 3030, 4040]

ALGORITHMS = ["SBOA", "MGOA", "RIME", "GMO", "KOA"]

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
    df = df.drop(columns=[ID_COLUMN])  # non-predictive identifier
    df = df.drop_duplicates()
    df[TARGET] = df[TARGET].astype("string").str.strip().str.lower().map({"good": 1, "bad": 0})
    df["Acidity"] = pd.to_numeric(df["Acidity"], errors="coerce")
    df = df.dropna()  # removes the trailing "Created_by_..." footer row
    df[TARGET] = df[TARGET].astype(int)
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
    split: pd.DataFrame = field(repr=False)


def make_split(df: pd.DataFrame) -> pd.DataFrame:
    """Two-stage stratified split 70/15/15 with random_state=42. Returns index -> set table."""
    X, y = df[FEATURES], df[TARGET]
    X_tmp, X_test, y_tmp, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_RANDOM_STATE, stratify=y)
    X_train, X_val, _, _ = train_test_split(
        X_tmp, y_tmp, test_size=VAL_SIZE_OF_REMAINING, random_state=SPLIT_RANDOM_STATE, stratify=y_tmp)
    parts = [pd.DataFrame({"row_index": X_train.index, "set": "train"}),
             pd.DataFrame({"row_index": X_val.index, "set": "validation"}),
             pd.DataFrame({"row_index": X_test.index, "set": "test"})]
    return pd.concat(parts, ignore_index=True)


def load_shared_data(path: str = DATA_PATH, split_file: str = SPLIT_FILE) -> SharedData:
    """Load the cleaned data and apply the shared split (created once, then reused from disk)."""
    df = load_clean_dataframe(path)
    if os.path.exists(split_file):
        split = pd.read_csv(split_file)
    else:
        split = make_split(df)
        os.makedirs(os.path.dirname(split_file), exist_ok=True)
        split.to_csv(split_file, index=False)

    def subset(name):
        idx = split.loc[split["set"] == name, "row_index"].to_numpy()
        return df.loc[idx, FEATURES], df.loc[idx, TARGET]

    X_train, y_train = subset("train")
    X_val, y_val = subset("validation")
    X_test, y_test = subset("test")
    assert len(set(X_train.index) & set(X_val.index)) == 0
    assert len(set(X_train.index) & set(X_test.index)) == 0
    assert len(set(X_val.index) & set(X_test.index)) == 0
    return SharedData(X_train, X_val, X_test, y_train, y_val, y_test, split)


# ---------------------------------------------------------------------------
# Decoding, model, fitness
# ---------------------------------------------------------------------------
def decode_solution(x) -> dict:
    """Shared conversion: round to nearest integer, then clip to the bounds."""
    x = np.clip(np.rint(np.asarray(x, dtype=float)), LOWER_BOUNDS, UPPER_BOUNDS).astype(int)
    return {name: int(v) for name, v in zip(PARAM_NAMES, x)}


def build_rf(params: dict) -> RandomForestClassifier:
    return RandomForestClassifier(**params, **RF_FIXED_PARAMS)


def evaluate_params(params: dict, X_fit, y_fit, X_eval, y_eval) -> tuple[float, float]:
    """Train on (X_fit, y_fit), return (F1-Macro, Accuracy) on (X_eval, y_eval)."""
    model = build_rf(params).fit(X_fit, y_fit)
    pred = model.predict(X_eval)
    return f1_score(y_eval, pred, average="macro"), accuracy_score(y_eval, pred)


class BudgetExhausted(Exception):
    """Raised when an optimizer asks for more than MAX_FE evaluations."""


class TrackedObjective:
    """Fitness = 1 - Validation F1-Macro, with evaluation counting and best-so-far history."""

    def __init__(self, data: SharedData, max_fe: int = MAX_FE):
        self.data = data
        self.max_fe = max_fe
        self.n_evals = 0
        self.iteration = 0  # updated by the runner (0 = initial population)
        self.best_fitness = np.inf
        self.best_f1 = np.nan
        self.best_acc = np.nan
        self.best_params = None
        self.history = []  # (eval_no, iteration, best_fitness, best_f1)

    def __call__(self, solution) -> float:
        if self.n_evals >= self.max_fe:
            raise BudgetExhausted
        params = decode_solution(solution)
        f1, acc = evaluate_params(params, self.data.X_train, self.data.y_train,
                                  self.data.X_val, self.data.y_val)
        fitness = 1.0 - f1
        self.n_evals += 1
        if fitness < self.best_fitness:  # strict: the first solution found keeps ties
            self.best_fitness, self.best_f1, self.best_acc, self.best_params = fitness, f1, acc, params
        self.history.append((self.n_evals, self.iteration, self.best_fitness, self.best_f1))
        return fitness


def make_problem(objective: TrackedObjective, seed: int):
    """Build a MEALPY Problem without its extra probe call to the objective."""
    from mealpy import FloatVar, Problem

    bounds = FloatVar(lb=LOWER_BOUNDS.tolist(), ub=UPPER_BOUNDS.tolist(), name="rf_params")
    problem = Problem(bounds=bounds, minmax="min", obj_func=objective, log_to=None, seed=seed)
    # MEALPY normally calls obj_func once on a random point to detect the number of
    # objectives. That would cost one extra RF training outside the search, so we
    # declare the single objective explicitly.
    problem._n_objs = 1
    problem.obj_weights = np.ones(1)
    return problem


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------
def run_single(algo_name: str, model_factory, data: SharedData, seed: int, run: int,
               max_fe: int = MAX_FE):
    objective = TrackedObjective(data, max_fe=max_fe)
    problem = make_problem(objective, seed)
    model = model_factory()

    original_evolve = model.evolve

    def tracked_evolve(epoch):  # lets the objective know the current iteration number
        objective.iteration = epoch
        return original_evolve(epoch)

    model.evolve = tracked_evolve

    start = time.perf_counter()
    stopped_by_budget = False
    try:
        model.solve(problem, seed=seed)
    except BudgetExhausted:
        stopped_by_budget = True
    elapsed = time.perf_counter() - start

    row = {
        "Algorithm": algo_name, "Run": run, "Seed": seed,
        "Best Fitness": objective.best_fitness,
        "Validation F1-Macro": objective.best_f1,
        "Validation Accuracy": objective.best_acc,
        **objective.best_params,
        "Execution Time": elapsed,
        "Function Evaluations": objective.n_evals,
    }
    conv = pd.DataFrame(objective.history, columns=["Evaluation Number", "Iteration Number",
                                                    "Current Best Fitness", "Current Best F1-Macro"])
    conv.insert(0, "Seed", seed)
    conv.insert(0, "Run", run)
    conv.insert(0, "Algorithm", algo_name)
    if not stopped_by_budget:
        # sanity check: MEALPY's own best must match ours
        assert np.isclose(model.g_best.target.fitness, objective.best_fitness), "best mismatch"
    return row, conv, stopped_by_budget


def run_experiment(algo_name: str, model_factory, data: SharedData, seeds=SEEDS,
                   out_dir: str | None = None, verbose: bool = True, resume: bool = True,
                   max_fe: int = MAX_FE):
    """Run all seeds, save the four required CSV files, return the DataFrames.

    With resume=True, runs already saved in the CSV files are loaded instead of re-run
    (useful if a long experiment is interrupted). Results are identical because every
    run is fully determined by its seed.
    """
    out_dir = out_dir or os.path.join(RESULTS_DIR, algo_name)
    os.makedirs(out_dir, exist_ok=True)
    runs_path = os.path.join(out_dir, f"{algo_name}_runs_results.csv")
    conv_path = os.path.join(out_dir, f"{algo_name}_convergence_history.csv")
    rows, convs = [], []
    done = set()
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
        row, conv, by_budget = run_single(algo_name, model_factory, data, seed, run, max_fe=max_fe)
        rows.append(row)
        convs.append(conv)
        if verbose:
            print(f"[{algo_name}] run {run:2d} seed {seed:4d} | fitness {row['Best Fitness']:.6f} "
                  f"| F1 {row['Validation F1-Macro']:.4f} | Acc {row['Validation Accuracy']:.4f} "
                  f"| FE {row['Function Evaluations']} | {row['Execution Time']:.1f}s"
                  + (" | stopped by budget" if by_budget else ""), flush=True)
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
    summary.to_csv(os.path.join(out_dir, f"{algo_name}_summary_statistics.csv"), index=False)
    return runs, convergence, best, test, summary


def select_best(runs: pd.DataFrame) -> pd.DataFrame:
    """Best run = highest Validation F1-Macro (lowest fitness). Ties: earliest run."""
    r = runs.sort_values(["Best Fitness", "Run"]).iloc[0]
    return pd.DataFrame([{
        "Algorithm": r["Algorithm"], "Best Run": int(r["Run"]), "Best Seed": int(r["Seed"]),
        "Best Fitness": r["Best Fitness"], "Best Validation F1-Macro": r["Validation F1-Macro"],
        "Best Validation Accuracy": r["Validation Accuracy"],
        **{p: int(r[p]) for p in PARAM_NAMES},
    }], columns=BEST_COLUMNS)


def final_test_evaluation(best: pd.DataFrame, data: SharedData) -> pd.DataFrame:
    """Refit on Train+Validation, evaluate once on the untouched Test Set."""
    b = best.iloc[0]
    params = {p: int(b[p]) for p in PARAM_NAMES}
    X_fit = pd.concat([data.X_train, data.X_val])
    y_fit = pd.concat([data.y_train, data.y_val])
    f1, acc = evaluate_params(params, X_fit, y_fit, data.X_test, data.y_test)
    return pd.DataFrame([{"Algorithm": b["Algorithm"], "Selected Run": int(b["Best Run"]),
                          "Test Accuracy": acc, "Test F1-Macro": f1, **params}], columns=TEST_COLUMNS)


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    fit = runs["Best Fitness"]
    return pd.DataFrame([{
        "Algorithm": runs["Algorithm"].iloc[0],
        "Best Fitness": fit.min(),
        "Average Fitness": fit.mean(),
        "Worst Fitness": fit.max(),
        "Std Fitness": fit.std(ddof=1),
        "Average Validation F1-Macro": runs["Validation F1-Macro"].mean(),
        "Average Validation Accuracy": runs["Validation Accuracy"].mean(),
        "Average Execution Time": runs["Execution Time"].mean(),
        "Average Function Evaluations": runs["Function Evaluations"].mean(),
    }])


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------
def run_baseline(data: SharedData, out_dir: str | None = None) -> pd.DataFrame:
    out_dir = out_dir or os.path.join(RESULTS_DIR, "Baseline")
    os.makedirs(out_dir, exist_ok=True)
    start = time.perf_counter()
    val_f1, val_acc = evaluate_params(BASELINE_PARAMS, data.X_train, data.y_train, data.X_val, data.y_val)
    elapsed = time.perf_counter() - start
    X_fit = pd.concat([data.X_train, data.X_val])
    y_fit = pd.concat([data.y_train, data.y_val])
    test_f1, test_acc = evaluate_params(BASELINE_PARAMS, X_fit, y_fit, data.X_test, data.y_test)
    res = pd.DataFrame([{
        "Algorithm": "Baseline", "Validation F1-Macro": val_f1, "Validation Accuracy": val_acc,
        "Fitness": 1 - val_f1, "Execution Time": elapsed,
        "Test Accuracy": test_acc, "Test F1-Macro": test_f1, **BASELINE_PARAMS,
    }])
    res.to_csv(os.path.join(out_dir, "Baseline_results.csv"), index=False)
    res[["Algorithm", "Test Accuracy", "Test F1-Macro", *PARAM_NAMES]].assign(**{"Selected Run": "-"})[
        TEST_COLUMNS].to_csv(os.path.join(out_dir, "Baseline_test_results.csv"), index=False)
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
        "CPU cores (logical)": os.cpu_count(),
        "RAM (GB)": _ram_gb(),
    }
    return pd.DataFrame(list(info.items()), columns=["Item", "Value"])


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
