"""Task 6: collect the five members' results and compare the algorithms.

Run from the repository root:

    python comparison/compare.py

Reads each algorithm's runs, test, convergence and baseline files from
algorithms/<ALGO>/results and writes Tables 1-3, the secondary analyses and the
five required figures to comparison/results and comparison/figures.
"""

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
ALGO_DIR = ROOT / "algorithms"
OUT = ROOT / "comparison" / "results"
FIG = ROOT / "comparison" / "figures"

ALGOS = ["SBOA", "MGOA", "RIME", "GMO", "KOA"]
SEEDS = [42, 100, 123, 202, 456, 789, 1010, 2024, 3030, 4040]
BUDGET = 1530
ALPHA = 0.05
# MGOA's results are stored with 6 decimals. Rounding every algorithm to the
# same precision before the paired tests keeps equal values equal, so they
# count as ties instead of tiny differences.
DECIMALS = 6
HP = ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf"]
COLORS = dict(SBOA="#1f77b4", MGOA="#ff7f0e", RIME="#2ca02c", GMO="#d62728", KOA="#9467bd")

RESULT_FILES = {
    "SBOA": "SBOA/results",
    "MGOA": "MGOA/results",
    "RIME": "RIME/results",
    "GMO": "GMO/results",
    "KOA": "KOA/results/KOA",
}
BASELINE_FILES = {
    "SBOA": "SBOA/results/Baseline_results.csv",
    "MGOA": None,  # only in the report: see MGOA_vs_baseline.csv
    "RIME": "RIME/results/Baseline_results.csv",
    "GMO": "GMO/results/Baseline_results.csv",
    "KOA": "KOA/results/Baseline/Baseline_results.csv",
}


def load_runs() -> pd.DataFrame:
    frames = []
    for algo in ALGOS:
        df = pd.read_csv(ALGO_DIR / RESULT_FILES[algo] / f"{algo}_runs_results.csv")
        assert len(df) == 10, f"{algo}: expected 10 runs, found {len(df)}"
        assert df["Seed"].tolist() == SEEDS, f"{algo}: seeds differ from the shared list"
        assert (df["Function Evaluations"] <= BUDGET).all(), f"{algo}: evaluation budget exceeded"
        frames.append(df)
    runs = pd.concat(frames, ignore_index=True)
    for col in ["Best Fitness", "Validation F1-Macro", "Validation Accuracy"]:
        runs[col] = runs[col].round(DECIMALS)
    return runs


def load_tests() -> pd.DataFrame:
    rows = []
    for algo in ALGOS:
        t = pd.read_csv(ALGO_DIR / RESULT_FILES[algo] / f"{algo}_test_results.csv").iloc[0]
        rows.append(t)
    return pd.DataFrame(rows).reset_index(drop=True)


def load_baselines() -> pd.DataFrame:
    rows = []
    for algo in ALGOS:
        if BASELINE_FILES[algo] is None:
            vb = pd.read_csv(ALGO_DIR / "MGOA/results/MGOA_vs_baseline.csv").set_index("Metric")["Baseline RF"]
            rows.append({"Algorithm": algo, "Validation F1-Macro": vb["Validation F1-Macro"],
                         "Validation Accuracy": vb["Validation Accuracy"],
                         "Test F1-Macro": vb["Test F1-Macro"], "Test Accuracy": vb["Test Accuracy"]})
            continue
        b = pd.read_csv(ALGO_DIR / BASELINE_FILES[algo]).iloc[0]
        rows.append({"Algorithm": algo, **{k: b[k] for k in
                     ["Validation F1-Macro", "Validation Accuracy", "Test F1-Macro", "Test Accuracy"]}})
    return pd.DataFrame(rows)


def load_histories() -> dict:
    """Best-so-far fitness per run, shape (10, BUDGET), for every algorithm with a history file."""
    out = {}
    for algo in ALGOS:
        path = ALGO_DIR / RESULT_FILES[algo] / f"{algo}_convergence_history.csv"
        if not path.exists():
            continue
        h = pd.read_csv(path).sort_values(["Run", "Evaluation Number"])
        out[algo] = np.vstack([g["Current Best Fitness"].to_numpy() for _, g in h.groupby("Run")])
    return out


def convergence_speed(curves: np.ndarray) -> pd.DataFrame:
    """Same definition the SBOA, RIME and MGOA members used: first evaluation at
    which 50%, 90% and 100% of the run's total improvement was reached."""
    rows = []
    for fit in curves:
        gain = fit[0] - fit[-1]

        def evals_to(frac):
            if gain <= 0:
                return 1
            return int(np.argmax(fit <= fit[0] - frac * gain + 1e-12)) + 1

        rows.append({"Evals to 50% of improvement": evals_to(0.5),
                     "Evals to 90% of improvement": evals_to(0.9),
                     "Evals to 100% (last improvement)": evals_to(1.0)})
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def pairwise_wilcoxon(runs: pd.DataFrame, metric: str) -> pd.DataFrame:
    wide = runs.pivot(index="Seed", columns="Algorithm", values=metric).loc[SEEDS]
    rows = []
    for a, b in combinations(ALGOS, 2):
        d = wide[a] - wide[b]
        nonzero = int((d != 0).sum())
        if nonzero == 0:
            stat, p = np.nan, 1.0
        else:
            res = wilcoxon(wide[a], wide[b], zero_method="wilcox", alternative="two-sided")
            stat, p = float(res.statistic), float(res.pvalue)
        rows.append({"Algorithm Pair": f"{a} vs {b}", "Mean A": wide[a].mean(), "Mean B": wide[b].mean(),
                     "Wins A": int((d > 0).sum()), "Wins B": int((d < 0).sum()), "Ties": 10 - nonzero,
                     "Wilcoxon Statistic": stat, "Raw p-value": p})
    out = pd.DataFrame(rows)
    out["Holm-adjusted p-value"] = holm(out["Raw p-value"])
    out["Significant (alpha=0.05)"] = np.where(out["Holm-adjusted p-value"] < ALPHA, "Yes", "No")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    runs = load_runs()
    tests = load_tests()
    base = load_baselines()
    hist = load_histories()
    runs.to_csv(OUT / "all_runs_results.csv", index=False)

    # Table 1: baseline vs best solution of each algorithm
    t1 = []
    for algo in ALGOS:
        r = runs[runs.Algorithm == algo]
        t = tests[tests.Algorithm == algo].iloc[0]
        best = r[r.Run == int(t["Selected Run"])].iloc[0]
        b = base[base.Algorithm == algo].iloc[0]
        t1.append({"Algorithm": algo, "Selected Run": int(best.Run), "Seed": int(best.Seed),
                   "Validation F1-Macro": best["Validation F1-Macro"],
                   "Validation Accuracy": best["Validation Accuracy"],
                   "Test F1-Macro": t["Test F1-Macro"], "Test Accuracy": t["Test Accuracy"],
                   **{h: int(best[h]) for h in HP},
                   "Baseline Validation F1-Macro": b["Validation F1-Macro"],
                   "Baseline Test F1-Macro": b["Test F1-Macro"],
                   "Test F1 gain over own baseline": t["Test F1-Macro"] - b["Test F1-Macro"]})
    t1 = pd.DataFrame(t1)
    t1.to_csv(OUT / "table1_baseline_vs_optimized.csv", index=False)
    base.to_csv(OUT / "baseline_per_member.csv", index=False)

    # Table 2: overall performance
    g = runs.groupby("Algorithm", sort=False)
    t2 = pd.DataFrame({
        "Best Fitness": g["Best Fitness"].min(),
        "Average Fitness": g["Best Fitness"].mean(),
        "Worst Fitness": g["Best Fitness"].max(),
        "Std Fitness": g["Best Fitness"].std(ddof=1),
        "Average Validation F1-Macro": g["Validation F1-Macro"].mean(),
        "Average Validation Accuracy": g["Validation Accuracy"].mean(),
        "Average Execution Time (s)": g["Execution Time"].mean(),
        "Average Function Evaluations": g["Function Evaluations"].mean(),
    }).loc[ALGOS]
    t2["Rank by Average Fitness"] = t2["Average Fitness"].rank(method="min").astype(int)
    t2.reset_index().to_csv(OUT / "table2_overall_performance.csv", index=False)

    # Table 3: pairwise Wilcoxon signed-rank on Validation F1-Macro, Holm-corrected
    t3 = pairwise_wilcoxon(runs, "Validation F1-Macro")
    t3.to_csv(OUT / "table3_wilcoxon_holm_f1.csv", index=False)
    # Secondary analysis on Validation Accuracy, reported separately as the PDF asks
    pairwise_wilcoxon(runs, "Validation Accuracy").to_csv(OUT / "secondary_wilcoxon_holm_accuracy.csv", index=False)

    # Friedman test and mean ranks across the 10 seeds (extra, not required)
    wide = runs.pivot(index="Seed", columns="Algorithm", values="Validation F1-Macro").loc[SEEDS, ALGOS]
    stat, p = friedmanchisquare(*[wide[a] for a in ALGOS])
    ranks = wide.rank(axis=1, ascending=False).mean().rename("Mean rank (1 = best)")
    fr = ranks.to_frame()
    fr["Friedman chi2"] = stat
    fr["Friedman p-value"] = p
    fr.reset_index().rename(columns={"index": "Algorithm"}).to_csv(OUT / "friedman_mean_ranks.csv", index=False)

    # Convergence speed: same definition for every algorithm
    speed = []
    for algo in ALGOS:
        if algo in hist:
            s = convergence_speed(hist[algo])
            source = "computed from convergence history"
        else:
            s = pd.read_csv(ALGO_DIR / "MGOA/results/MGOA_convergence_analysis.csv").iloc[:, 3:6]
            source = "MGOA convergence analysis table"
        row = s.mean().round(1).to_dict()
        row.update({"Algorithm": algo, "Source": source})
        speed.append(row)
    speed = pd.DataFrame(speed)[["Algorithm", "Evals to 50% of improvement", "Evals to 90% of improvement",
                                 "Evals to 100% (last improvement)", "Source"]]
    speed.to_csv(OUT / "convergence_speed.csv", index=False)

    # Mean best-so-far fitness at checkpoints
    cps = [30, 180, 330, 630, 930, 1230, 1530]
    pd.DataFrame({algo: [hist[algo][:, c - 1].mean() for c in cps] for algo in hist},
                 index=pd.Index(cps, name="Evaluation")).reset_index().to_csv(
        OUT / "mean_fitness_at_checkpoints.csv", index=False)

    # Figure 1: convergence curves
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(1, BUDGET + 1)
    for algo, curves in hist.items():
        ax.plot(x, curves.mean(axis=0), label=f"{algo} (mean of 10 runs)", color=COLORS[algo], lw=2)
    ax.set_xlabel("Objective-function evaluations")
    ax.set_ylabel("Mean best-so-far fitness (1 - Validation F1-Macro)")
    ax.set_title("Mean convergence curves over 10 runs")
    ax.set_ylim(0.118, 0.150)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig1_convergence_curves.png", dpi=200)
    plt.close(fig)

    # Figure 2: fitness boxplot
    fig, ax = plt.subplots(figsize=(9, 5.5))
    data = [runs[runs.Algorithm == a]["Best Fitness"] for a in ALGOS]
    bp = ax.boxplot(data, tick_labels=ALGOS, patch_artist=True, showmeans=True, showfliers=False)
    for patch, a in zip(bp["boxes"], ALGOS):
        patch.set_facecolor(COLORS[a])
        patch.set_alpha(0.35)
    for i, d in enumerate(data, start=1):
        ax.scatter(np.full(len(d), i) + np.random.default_rng(0).uniform(-0.08, 0.08, len(d)), d,
                   color="black", s=12, zorder=3)
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Final best fitness (1 - Validation F1-Macro)")
    ax.set_title("Final fitness of 10 runs per algorithm (lower is better)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_fitness_boxplot.png", dpi=200)
    plt.close(fig)

    def bar(values, errors, ylabel, title, fname, ylim=None, fmt="{:.4f}"):
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(ALGOS, values, yerr=errors, capsize=4, color=[COLORS[a] for a in ALGOS], alpha=0.8)
        for b_, v, e in zip(bars, values, errors):
            ax.annotate(fmt.format(v), (b_.get_x() + b_.get_width() / 2, v + e), ha="center", va="bottom",
                        xytext=(0, 4), textcoords="offset points", fontsize=9)
        ax.set_xlabel("Algorithm")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / fname, dpi=200)
        plt.close(fig)

    # Figure 3: execution time
    bar(t2["Average Execution Time (s)"].values, g["Execution Time"].std().loc[ALGOS].values,
        "Average execution time per run (s), +/- 1 std", "Average execution time per run",
        "fig3_execution_time.png", fmt="{:.0f}")
    # Figure 4: validation F1
    bar(t2["Average Validation F1-Macro"].values, t2["Std Fitness"].values,
        "Average Validation F1-Macro, +/- 1 std", "Validation F1-Macro over 10 runs",
        "fig4_validation_f1.png", ylim=(0.865, 0.885))

    # Figure 5: final test accuracy and F1
    fig, ax = plt.subplots(figsize=(9, 5))
    xi = np.arange(len(ALGOS))
    w = 0.38
    for off, col, lab in [(-w / 2, "Test Accuracy", "Test Accuracy"), (w / 2, "Test F1-Macro", "Test F1-Macro")]:
        vals = t1[col].values
        bars = ax.bar(xi + off, vals, w, label=lab, alpha=0.85)
        for b_, v in zip(bars, vals):
            ax.annotate(f"{v:.4f}", (b_.get_x() + b_.get_width() / 2, v), ha="center", va="bottom",
                        xytext=(0, 3), textcoords="offset points", fontsize=8)
    ax.set_xticks(xi, ALGOS)
    ax.set_xlabel("Algorithm (best run, refit on Train + Validation)")
    ax.set_ylabel("Score on the untouched Test set")
    ax.set_title("Final Test Accuracy and F1-Macro")
    ax.set_ylim(0.855, 0.880)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_test_accuracy_f1.png", dpi=200)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(t2.round(6).to_string())
    print()
    print(t1.round(6).to_string(index=False))
    print()
    print(t3.round(4).to_string(index=False))
    print()
    print(fr.round(4).to_string())
    print()
    print(speed.to_string(index=False))


if __name__ == "__main__":
    main()
