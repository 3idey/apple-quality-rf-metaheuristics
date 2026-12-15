"""Shared code for Person 3's CrayfishOA Random Forest tuning.

Both notebook/CrayfishOA_RF_Optimization.ipynb and src/run_experiments.py import this module,
so the data split, model, decoding, objective and run procedure are identical in both.
All settings follow the team's shared methodology (SC_Tasks.pdf) and must not be changed.
"""
import os
os.environ.setdefault("TQDM_DISABLE", "1")  # silence MEALPY's per-epoch progress bars

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from mealpy import FloatVar
from mealpy.swarm_based.CrayfishOA import OriginalCrayfishOA

# ----------------------------------------------------------------------------- paths
# Single source of truth for locations: everything is relative to the project root (the parent of src/).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"          # apple_quality.csv, split_indices.json
RESULTS_DIR = PROJECT_ROOT / "results"    # required CSV outputs + saved test predictions
FIGURES_DIR = PROJECT_ROOT / "figures"    # PNG plots
RAW_RUNS_DIR = PROJECT_ROOT / "raw_runs"  # per-run logs/summaries, runner log
DATA_CSV = DATA_DIR / "apple_quality.csv"
if not DATA_CSV.exists():  # in the team repository the dataset sits in data/ at the root
    DATA_CSV = PROJECT_ROOT.parents[1] / "data" / "apple_quality.csv"

ALGORITHM = "CrayfishOA"
SEEDS = [42, 100, 123, 202, 456, 789, 1010, 2024, 3030, 4040]
POP_SIZE, EPOCH, MAX_FE = 30, 50, 1530

FEATURES = ["Size", "Weight", "Sweetness", "Crunchiness", "Juiciness", "Ripeness", "Acidity"]
TARGET = "Quality"

PARAM_NAMES = ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf"]
LB_INT = dict(zip(PARAM_NAMES, [50, 3, 2, 1]))
UB_INT = dict(zip(PARAM_NAMES, [300, 30, 20, 10]))
CORNER = tuple(LB_INT.values())  # (50, 3, 2, 1)

FIXED_RF_PARAMS = dict(max_features="sqrt", random_state=42, bootstrap=True, criterion="gini",
                       class_weight=None, n_jobs=-1)
BASELINE = dict(n_estimators=200, max_depth=11, min_samples_split=5, min_samples_leaf=3)


# ----------------------------------------------------------------------------- data
def load_and_clean(path=DATA_CSV):
    """Return (raw, df): raw CSV and the cleaned frame (7 float features + 0/1 target)."""
    raw = pd.read_csv(path)
    junk_mask = raw["A_id"].isna()  # the "Created_by_..." footer is the only row without an A_id
    assert junk_mask.sum() == 1 and junk_mask.iloc[-1], "expected exactly one junk row, at the end"
    df = raw.loc[~junk_mask].drop(columns=["A_id"]).copy()
    df["Acidity"] = df["Acidity"].astype(float)
    df[TARGET] = df[TARGET].map({"bad": 0, "good": 1})

    assert df.shape == (4000, 8), df.shape
    assert df[FEATURES].shape == (4000, 7)
    assert df.notna().all().all(), "NaNs after cleaning"
    assert set(df[TARGET].unique()) == {0, 1}
    assert (df.index == raw.loc[~junk_mask, "A_id"].astype(int)).all()  # index == original A_id
    return raw, df


def split_data(df):
    """Two-stage stratified 70/15/15 split with random_state=42. Returns a dict of frames/series."""
    X, y = df[FEATURES], df[TARGET]
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.15 / 0.85,
                                                      stratify=y_temp, random_state=42)
    sets = [set(X_train.index), set(X_val.index), set(X_test.index)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert sum(map(len, sets)) == len(df)
    return dict(X=X, y=y, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test)


def load_data(path=DATA_CSV):
    return split_data(load_and_clean(path)[1])


# ----------------------------------------------------------------------------- model
def make_rf(**hp):
    """The single RF constructor used everywhere: 4 tuned hyperparameters + the fixed team settings."""
    return RandomForestClassifier(**hp, **FIXED_RF_PARAMS)


def decode(solution):
    """Continuous MEALPY position -> dict of 4 valid integer RF hyperparameters (round, then clip)."""
    return {name: int(np.clip(np.round(x), LB_INT[name], UB_INT[name]))
            for name, x in zip(PARAM_NAMES, solution)}


# ----------------------------------------------------------------------------- objective
class RFObjective:
    """Callable fitness for MEALPY: fit RF on train, return 1 - F1_macro on validation, log every call.

    No caching: every call trains a new forest. Best-so-far changes only on strict improvement
    (same rule as MEALPY), so on ties the first configuration found is kept.
    """

    def __init__(self, data, pop_size, run=None, seed=None, progress=None):
        self.data = data
        self.pop_size, self.run, self.seed = pop_size, run, seed
        self.progress = progress  # optional callable(self) called at the end of every iteration block
        self.log = []
        self.n_evals = 0
        self.best_fitness, self.best_f1, self.best_acc, self.best_params = np.inf, None, None, None
        self._seen = set()

    def __call__(self, solution):
        d = self.data
        self.n_evals += 1
        params = decode(solution)
        t0 = time.perf_counter()
        pred = make_rf(**params).fit(d["X_train"], d["y_train"]).predict(d["X_val"])
        f1 = f1_score(d["y_val"], pred, average="macro")
        acc = accuracy_score(d["y_val"], pred)
        eval_time = time.perf_counter() - t0
        fitness = 1.0 - f1

        if fitness < self.best_fitness:
            self.best_fitness, self.best_f1, self.best_acc, self.best_params = fitness, f1, acc, params
        key = tuple(params.values())
        self._seen.add(key)

        self.log.append({
            "Run": self.run, "Seed": self.seed, "eval": self.n_evals,
            "iteration": (self.n_evals - 1) // self.pop_size,
            "fitness": fitness, "f1": f1, "accuracy": acc, **params,
            "best_fitness": self.best_fitness, "best_f1": self.best_f1, "best_accuracy": self.best_acc,
            **{f"best_{k}": v for k, v in self.best_params.items()},
            "eval_time_s": eval_time,
            **{f"at_lb_{k}": params[k] == LB_INT[k] for k in PARAM_NAMES},
            **{f"at_ub_{k}": params[k] == UB_INT[k] for k in PARAM_NAMES},
            "is_corner_50_3_2_1": key == CORNER,
            "distinct_configs": len(self._seen),
            "raw_solution": np.round(np.asarray(solution, float), 4).tolist(),
        })
        if self.progress is not None and self.n_evals % self.pop_size == 0:
            self.progress(self)
        return fitness

    def log_df(self):
        return pd.DataFrame(self.log)


# ----------------------------------------------------------------------------- one run
def run_crayfish(data, seed, pop_size=POP_SIZE, epoch=EPOCH, run=None, verbose=True, progress=None):
    """One complete CrayfishOA run + consistency checks. Execution time covers solve() only."""
    obj = RFObjective(data, pop_size=pop_size, run=run, seed=seed, progress=progress)
    problem = {"bounds": FloatVar(lb=list(LB_INT.values()), ub=list(UB_INT.values()), name="rf_hp"),
               "minmax": "min", "obj_func": obj, "log_to": None}
    model = OriginalCrayfishOA(epoch=epoch, pop_size=pop_size)
    t0 = time.perf_counter()
    g_best = model.solve(problem, seed=seed, termination={"max_fe": MAX_FE})
    elapsed = time.perf_counter() - t0
    log = obj.log_df()

    # 1) evaluation count
    n_epochs = len(model.history.list_global_best_fit)
    assert obj.n_evals == pop_size * (n_epochs + 1) <= MAX_FE, (obj.n_evals, n_epochs)
    # 2) derived iteration numbers == MEALPY epochs (0 = initial population)
    assert log["iteration"].max() == n_epochs
    assert (log.groupby("iteration").size() == pop_size).all()
    # 3) best-so-far matches MEALPY after every epoch 1..n and at the end
    #    (MEALPY drops the initial-population entry from its history at the end of solve())
    end_of_iter_best = log.groupby("iteration")["best_fitness"].last().to_numpy()[1:]
    mealpy_best = np.asarray(model.history.list_global_best_fit, dtype=float)
    assert np.array_equal(end_of_iter_best, mealpy_best), (end_of_iter_best, mealpy_best)
    assert g_best.target.fitness == obj.best_fitness, (g_best.target.fitness, obj.best_fitness)
    # 4) decoded g_best params == wrapper best params, or a reported exact tie
    mealpy_params = decode(g_best.solution)
    tie_note = ""
    if mealpy_params != obj.best_params:
        tied = log[(log[PARAM_NAMES] == pd.Series(mealpy_params)).all(axis=1)]
        assert len(tied) and (tied["fitness"] == obj.best_fitness).all(), "g_best params differ and are NOT a tie"
        tie_note = f"exact fitness tie: MEALPY kept {mealpy_params}, wrapper reports first-found {obj.best_params}"
    if verbose:
        print(f"seed={seed}: {obj.n_evals} evals, {n_epochs} epochs, {elapsed:.1f}s, "
              f"best fitness={obj.best_fitness:.6f} (F1={obj.best_f1:.6f}, acc={obj.best_acc:.6f}), "
              f"params={obj.best_params}"
              + (f"\n  NOTE: {tie_note}" if tie_note else "\n  all consistency checks passed"), flush=True)
    return {"objective": obj, "log": log, "model": model, "elapsed": elapsed, "n_epochs": n_epochs,
            "tie_note": tie_note}
