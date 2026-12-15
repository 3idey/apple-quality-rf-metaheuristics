"""Run the 10 CrayfishOA runs (Person 3). Resumable: finished runs are skipped on restart.

Per run, two files are written atomically (temp file + os.replace) to the output folder (default raw_runs/):
  run_XX_seed_YYYY.log.csv       every objective evaluation (convergence + bound diagnostics)
  run_XX_seed_YYYY.summary.json  best solution, execution time (solve() only), evaluation count
The summary is written last, so its presence marks a run as complete.

Usage (from the project root):
        .venv/bin/python src/run_experiments.py                 # production settings -> raw_runs/
        .venv/bin/python src/run_experiments.py --pop 5 --epoch 1 --outdir /tmp/x --seeds 42 100   # quick test
"""
import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

import crayfish_lib as cl


def atomic_write_text(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def environment():
    try:
        commit = json.loads(metadata.distribution("mealpy").read_text("direct_url.json"))["vcs_info"]["commit_id"]
    except Exception:
        commit = "unknown"
    return {"python": sys.version.split()[0], "mealpy": metadata.version("mealpy"), "mealpy_commit": commit,
            "scikit-learn": metadata.version("scikit-learn"), "numpy": metadata.version("numpy"),
            "pandas": metadata.version("pandas"), "platform": platform.platform(), "cpu_count": os.cpu_count()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=cl.POP_SIZE)
    ap.add_argument("--epoch", type=int, default=cl.EPOCH)
    ap.add_argument("--outdir", default=str(cl.RAW_RUNS_DIR))
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="subset of the shared seeds (run numbers keep their position in the shared list)")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    atomic_write_text(out / "environment.json", json.dumps(env, indent=2))
    print(f"[{datetime.now():%H:%M:%S}] start: pop={args.pop} epoch={args.epoch} max_fe={cl.MAX_FE} "
          f"outdir={out} env={env}", flush=True)

    data = cl.load_data(cl.DATA_CSV)
    seeds = args.seeds if args.seeds else cl.SEEDS
    for seed in seeds:
        run = cl.SEEDS.index(seed) + 1
        stem = f"run_{run:02d}_seed_{seed}"
        if (out / f"{stem}.summary.json").exists():
            print(f"[{datetime.now():%H:%M:%S}] run {run:2d} (seed {seed}): already done, skipping", flush=True)
            continue

        print(f"[{datetime.now():%H:%M:%S}] run {run:2d} (seed {seed}): started", flush=True)
        t_start = time.time()

        def progress(obj, run=run, seed=seed, t_start=t_start):
            it = (obj.n_evals - 1) // obj.pop_size
            if it % 10 == 0 or it == args.epoch:
                print(f"    run {run:2d} iter {it:3d}/{args.epoch}  evals {obj.n_evals:4d}  "
                      f"best fitness {obj.best_fitness:.6f}  ({time.time() - t_start:6.0f}s)", flush=True)

        res = cl.run_crayfish(data, seed=seed, pop_size=args.pop, epoch=args.epoch, run=run,
                              verbose=False, progress=progress)
        obj, log = res["objective"], res["log"]

        post = log[log["iteration"] > 0]
        summary = {
            "Algorithm": cl.ALGORITHM, "Run": run, "Seed": seed,
            "Best Fitness": obj.best_fitness, "Validation F1-Macro": obj.best_f1,
            "Validation Accuracy": obj.best_acc, **obj.best_params,
            "Execution Time": res["elapsed"], "Function Evaluations": obj.n_evals,
            "epochs": res["n_epochs"], "pop_size": args.pop, "tie_note": res["tie_note"],
            "corner_share_all": float(log["is_corner_50_3_2_1"].mean()),
            "corner_share_post_init": float(post["is_corner_50_3_2_1"].mean()) if len(post) else None,
            "distinct_configs": int(log["distinct_configs"].iloc[-1]),
            "finished_at": datetime.now().isoformat(timespec="seconds"), "environment": env,
        }
        # log first, summary last (summary marks completion)
        atomic_write_text(out / f"{stem}.log.csv", log.to_csv(index=False))
        atomic_write_text(out / f"{stem}.summary.json", json.dumps(summary, indent=2))
        print(f"[{datetime.now():%H:%M:%S}] run {run:2d} (seed {seed}): done in {res['elapsed']:.1f}s, "
              f"{obj.n_evals} evals, best fitness {obj.best_fitness:.6f} (F1 {obj.best_f1:.6f}), "
              f"params {obj.best_params}, corner share {summary['corner_share_all']:.1%}"
              + (f"\n    NOTE: {res['tie_note']}" if res["tie_note"] else ""), flush=True)

    done = sorted(out.glob("run_*.summary.json"))
    print(f"[{datetime.now():%H:%M:%S}] finished: {len(done)} run summaries in {out}", flush=True)


if __name__ == "__main__":
    main()
