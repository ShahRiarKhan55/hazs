"""Grid search (notebook 05) for several seeds, resumable.
Usage: python scripts/run_grid.py [seed ...]"""
import os, sys
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
from concurrent.futures import ProcessPoolExecutor

from nbload import code_cells, load_notebook
from config import OUT_DIR, SEEDS_GRID, WORKERS


def settings(seed, tasks):
    g = load_notebook("05_grid_search", cells=[0])
    g.update(SEED=seed, RUN_OUT=os.path.join(OUT_DIR, "grid", f"seed{seed}"), TASKS=tasks)
    return g


def task(job):
    seed, pct, ci = job
    exec(code_cells("05_grid_search")[1], settings(seed, [(pct, ci)]))


if __name__ == "__main__":
    with ProcessPoolExecutor(WORKERS) as ex:
        for seed in [int(s) for s in sys.argv[1:]] or SEEDS_GRID:
            parts = os.path.join(OUT_DIR, "grid", f"seed{seed}", "parts")
            jobs = [(seed, p, ci) for p in range(1, 10) for ci in range(5) if not os.path.exists(os.path.join(parts, f"s{p}_c{ci}.csv"))]
            list(ex.map(task, jobs))
            exec(code_cells("05_grid_search")[2], settings(seed, []))
