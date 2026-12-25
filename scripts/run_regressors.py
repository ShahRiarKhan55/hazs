"""SVR, MLP and DGP on the saved training points (notebook 04), all 50 FPGAs, resumable.
Run scripts/run_seeds.py first.
Usage: python scripts/run_regressors.py [svr mlp dgp] [seed ...]"""
import os, sys, glob
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from nbload import load_notebook
from config import OUT_DIR, SEEDS_REGRESSOR, WORKERS

O = os.path.join(OUT_DIR, "regressors")
LABEL = {"hybrid": "HAZS", "svts": "SVTS", "raw_al": "RVS"}
NS = {}


def task(job):
    seed, method, reg, fpga, out = job
    if not NS:
        NS.update(load_notebook("04_regressors", tag="def"))
    rows = [(seed, method, reg, fpga, path, *NS["evaluate_path"](method, reg, fpga, path, seed)) for path in range(1, 33)]
    pd.DataFrame(rows, columns=["seed", "method", "reg", "FPGA", "PATH", "Delta", "n_train"]).to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)


def summarize():
    rows = []
    for seed in SEEDS_REGRESSOR:
        for m, label in LABEL.items():
            for f in glob.glob(os.path.join(OUT_DIR, "runs", m, f"seed{seed}", "out", "*_delta_overall.csv")):
                rows.append((seed, f"gpr_{label}", pd.read_csv(f).iloc[0, 0]))
            for reg in ("svr", "mlp", "dgp"):
                parts = glob.glob(os.path.join(O, "parts", f"seed{seed}", f"{m}_{reg}_fpga*.csv"))
                if len(parts) == 50:
                    d = pd.concat(map(pd.read_csv, parts))
                    rows.append((seed, f"{reg}_{label}", d.groupby("FPGA").Delta.mean().mean()))
    d = pd.DataFrame(rows, columns=["seed", "key", "delta"])
    d.to_csv(os.path.join(O, "per_seed_overall.csv"), index=False)
    d.groupby("key").delta.agg(["mean", "std", "min", "max", "count"]).to_csv(os.path.join(O, "summary.csv"))


if __name__ == "__main__":
    regs = [a for a in sys.argv[1:] if a.isalpha()] or ["svr", "mlp", "dgp"]
    seeds = [int(a) for a in sys.argv[1:] if a.isdigit()] or SEEDS_REGRESSOR
    with ProcessPoolExecutor(WORKERS) as ex:
        for seed in seeds:
            d = os.path.join(O, "parts", f"seed{seed}")
            os.makedirs(d, exist_ok=True)
            jobs = [(seed, m, r, f, os.path.join(d, f"{m}_{r}_fpga{f}.csv")) for f in range(1, 51) for r in regs for m in LABEL]
            list(ex.map(task, [j for j in jobs if not os.path.exists(j[-1])]))
            summarize()
            print("seed", seed, "done", flush=True)
