"""HOST2018 multi-seed runs of notebook 07.
Usage: python scripts/run_host.py [configuration] [seed ...]"""
import glob, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

from nbload import ROOT, code_cells
from config import HOST_CONFIG, OUT_DIR, SEEDS, WORKERS


def sub(text, pattern, new):
    text, k = re.subn(pattern, lambda m: new, text, flags=re.M)
    assert k == 1, (pattern, k)
    return text


def execute(cells, d, extra_env={}):
    os.makedirs(d + "/out", exist_ok=True)
    with open(d + "/run.py", "w", encoding="utf8", newline="\n") as f:
        f.write("\n\n".join(cells))
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONPATH=ROOT,
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", **extra_env)
    t = time.time()
    with open(d + "/run.log", "w", encoding="utf8") as log:
        rc = subprocess.call([sys.executable, d + "/run.py"], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=d)
    ok = rc == 0 and len(glob.glob(d + "/out/*_delta_overall.csv")) == 1
    if ok:
        for x in glob.glob(d + "/out/FPGA*"):
            if not x.endswith("FPGA1T"):
                shutil.rmtree(x)
        for x in glob.glob(d + "/out/combined_*.csv"):
            os.remove(x)
        open(d + "/DONE", "w").write(f"{time.time() - t:.0f}\n")
    print(f"{time.ctime()} {d} {'done' if ok else f'FAILED rc={rc}'} {time.time() - t:.0f}s", flush=True)


def pool(function, jobs):
    with ThreadPoolExecutor(WORKERS) as ex:
        for f in [ex.submit(function, j) for j in jobs]:
            f.result()

LABEL = {"hybrid": "HAZS", "svts": "SVTS", "raw_al": "RVS"}


def run(job):
    method, seed, config = job
    d = os.path.join(OUT_DIR, "host2018", "runs", config, method, f"seed{seed}").replace("\\", "/")
    if os.path.exists(d + "/DONE"):
        return
    c = code_cells("07_HOST2018", tag=LABEL[method])
    c[0] = sub(c[0], r"^RUN_OUT = .*$", f'RUN_OUT = r"{d}/out"')
    c[0] = sub(c[0], r"^SEED = .*$", f"SEED = {seed}")
    execute(c, d, {"HAZS_HOST_CONFIG": config})


if __name__ == "__main__":
    config = sys.argv[1] if len(sys.argv) > 1 else HOST_CONFIG
    pool(run, [(m, s, config) for s in [int(a) for a in sys.argv[2:]] or SEEDS for m in LABEL])
