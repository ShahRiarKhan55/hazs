"""Convergence runs (notebook 06) for several seeds, resumable.
Usage: python scripts/run_convergence.py [seed ...]"""
import os, sys
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
from concurrent.futures import ProcessPoolExecutor

from nbload import load_notebook
from config import SEEDS_CONVERGENCE, WORKERS

NS = {}


def notebook():
    if not NS:
        NS.update(load_notebook("06_convergence", tag="def"))
    return NS


def task(job):
    notebook()["task"](job)


if __name__ == "__main__":
    nb = notebook()
    with ProcessPoolExecutor(WORKERS) as ex:
        for seed in [int(s) for s in sys.argv[1:]] or SEEDS_CONVERGENCE:
            jobs = [(m, seed, p) for m in nb["NOTEBOOK"] for p in range(1, 33) if not os.path.exists(nb["part"](seed, m, p))]
            list(ex.map(task, jobs))
            nb["combine"](seed)
            print("seed", seed, "done", flush=True)
