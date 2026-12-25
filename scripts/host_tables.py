"""HOST2018 tables, tests and per-seed figure.
Usage: python scripts/host_tables.py [configuration]"""
import os, sys, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

import nbload
from config import HOST_CONFIG, OUT_DIR, SEEDS

O = os.path.join(OUT_DIR, "host2018")
CFG = sys.argv[1] if len(sys.argv) > 1 else HOST_CONFIG
M = {"hybrid": ("hybrid_svss_asde", "HAZS"), "svts": ("svts", "SVTS"), "raw_al": ("raw_al", "RVS")}
sfx = "" if CFG == "room_D10ms" else "_" + CFG


def rd(m, s, kind):
    return pd.read_csv(glob.glob(f"{O}/runs/{CFG}/{m}/seed{s}/out/*_delta_{kind}.csv")[0])


rows, boards, paths = [], [], []
for s in SEEDS:
    for m, (_, name) in M.items():
        if not os.path.exists(f"{O}/runs/{CFG}/{m}/seed{s}/DONE"): continue
        pf = rd(m, s, "per_fpga"); pp = rd(m, s, "per_path"); d = pf.Delta
        rows.append(dict(seed=s, method=name, overall=d.mean(), std=d.std(), min=d.min(), max=d.max(), range=d.max() - d.min(),
                         worst_board=int(pf.FPGA[d.idxmax()]), best_board=int(pf.FPGA[d.idxmin()]), boards=len(d)))
        boards.append(pf.assign(seed=s, method=name)); paths.append(pp.assign(seed=s, method=name))
P = pd.DataFrame(rows); P.round(6).to_csv(f"{O}/per_seed{sfx}.csv", index=False)
pd.concat(boards).round(6).to_csv(f"{O}/per_board{sfx}.csv", index=False)
pd.concat(paths).round(6).to_csv(f"{O}/per_path{sfx}.csv", index=False)
W = P.pivot(index="seed", columns="method", values="overall")[["HAZS", "SVTS", "RVS"]]
if CFG != "room_D10ms":
    W["HAZS_rank"] = W[["HAZS", "SVTS", "RVS"]].rank(axis=1)["HAZS"].astype(int); W.round(6).to_csv(f"{O}/hazs_rank{sfx}.csv"); print(W.round(5).to_string()); sys.exit()
W.round(6).to_csv(f"{O}/table_per_seed_overall.csv")

S = P.groupby("method")[["overall", "std", "min", "max", "range"]].agg(["mean", "std", "min", "max"]).loc[["HAZS", "SVTS", "RVS"]]
S.round(5).to_csv(f"{O}/method_summary.csv")
V = pd.DataFrame({m: (W[m] - W["HAZS"]) / W[m] * 100 for m in ("SVTS", "RVS")})
V.round(3).to_csv(f"{O}/hazs_below_percent_per_seed.csv")
T = []
for m in ("SVTS", "RVS"):
    p = wilcoxon(W["HAZS"], W[m]).pvalue
    T.append(dict(vs=m, pct_below_mean=V[m].mean(), pct_below_min=V[m].min(), pct_below_max=V[m].max(), seeds_hazs_wins=int((W["HAZS"] < W[m]).sum()),
                  n_seeds=len(W), wilcoxon_p=p, mean_diff=(W[m] - W["HAZS"]).mean(), seed_std_of_gap=(W[m] - W["HAZS"]).std()))
T = pd.DataFrame(T); T.round(6).to_csv(f"{O}/comparison_vs_hazs.csv", index=False)
allwin = int(((W["HAZS"] < W["SVTS"]) & (W["HAZS"] < W["RVS"])).sum())
worst = P.loc[P.groupby("method")["max"].idxmax()][["method", "seed", "max", "worst_board"]]; worst.round(5).to_csv(f"{O}/worst_board.csv", index=False)

tex = ["\\begin{tabular}{lccccc}", "\\toprule", "Method & Mean $\\bar{\\delta}$ & Std & Min & Max & Range \\\\", "\\midrule"]
for m, short in (("RVS", "RVS"), ("SVTS", "SVTS"), ("HAZS", "HAZS (Proposed)")):
    r = S.loc[m]; cell = lambda c: f"{r[(c, 'mean')]:.4f} $\\pm$ {r[(c, 'std')]:.4f}"
    tex.append(f"{short} & " + " & ".join(cell(c) for c in ("overall", "std", "min", "max", "range")) + " \\\\")
tex += ["\\bottomrule", "\\end{tabular}"]
open(f"{O}/table_host_20seeds.tex", "w").write("\n".join(tex) + "\n")

plt.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(9, 4.5))
for (m, c, mk) in (("RVS", "#E74C3C", "o"), ("SVTS", "#2ECC71", "s"), ("HAZS", "#9B59B6", "^")):
    ax.plot(W.index, W[m], marker=mk, color=c, ls="--", label=m, lw=2 if m == "HAZS" else 1.3)
    ax.axhline(W[m].mean(), color=c, lw=0.8, alpha=0.5)
ax.set_xlabel("Seed"); ax.set_ylabel(r"Mean $\bar{\delta}$ (217 boards)"); ax.set_xticks(W.index); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
for e in ("pdf", "png"): fig.savefig(f"{O}/delta_vs_seed_host2018.{e}", dpi=200)

print(W.round(5).to_string()); print(S.round(5).to_string()); print(T.round(5).to_string()); print("HAZS lowest of all three in", allwin, "of", len(W)); print(worst.round(4).to_string())
