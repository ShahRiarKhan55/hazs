"""Table 1, Wilcoxon tests, per-FPGA and per-seed values from the Artix-7 runs.
Usage: python scripts/paper_tables.py"""
import os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

import nbload
from config import OUT_DIR, SEEDS

O, R = os.path.join(OUT_DIR, "paper"), os.path.join(OUT_DIR, "runs")
os.makedirs(O, exist_ok=True)
M = {"RVS": ("raw_al", "raw_al"), "SVTS": ("svts", "svts"), "HAZS (Proposed)": ("hybrid", "hybrid_svts_sde")}
H = "HAZS (Proposed)"


def load(name, seed, kind):
    folder, tag = M[name]
    return pd.read_csv(f"{R}/{folder}/seed{seed}/out/{tag}_delta_{kind}.csv")


def table(path, head, rows, cols):
    open(f"{O}/{path}", "w", encoding="utf8").write("\n".join(
        [r"\begin{tabular}{" + cols + "}", r"\toprule", head + r" \\", r"\midrule"] + [r + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}", ""]))


F = {m: np.array([load(m, s, "per_fpga").sort_values("FPGA").Delta.values for s in SEEDS]) for m in M}
P = {m: np.array([load(m, s, "per_path").sort_values(["FPGA", "PATH"]).Delta.values for s in SEEDS]) for m in M}
assert all(F[m].shape == (len(SEEDS), 50) and P[m].shape == (len(SEEDS), 1600) for m in M)
assert all(np.allclose(P[m].reshape(len(SEEDS), 50, 32).mean(2), F[m], atol=1e-9) for m in M)

stats = {"Mean": lambda a: a.mean(1), "Std": lambda a: a.std(1, ddof=1), "Min": lambda a: a.min(1), "Max": lambda a: a.max(1), "Range": lambda a: a.max(1) - a.min(1)}
T = {m: {k: f(F[m]) for k, f in stats.items()} for m in M}
pd.DataFrame([{"Method": m, **{f"{k}_{n}": v for k in stats for n, v in (("mean", T[m][k].mean()), ("std_over_seeds", T[m][k].std(ddof=1)))}} for m in M]).to_csv(O + "/table1_overall.csv", index=False)
best = {k: min(M, key=lambda m: T[m][k].mean()) for k in ("Mean", "Std", "Max", "Range")}
rows = []
for m in M:
    cells = []
    for k in stats:
        v = f"{T[m][k].mean():.4f}"
        v = rf"\textbf{{{v}}}" if best.get(k) == m else v
        cells.append(rf"{v} $\pm$ {T[m][k].std(ddof=1):.4f}")
    rows.append(" & ".join([m] + cells))
table("table1_overall.tex", r"Method & Mean $\bar{\delta}$ & Std & Min & Max & Range", rows, "lccccc")

x = np.arange(1, 51)
pd.DataFrame({"FPGA": x, **{f"{m.split()[0]}_{k}": v for m in M for k, v in (("mean", F[m].mean(0)), ("std", F[m].std(0, ddof=1)))}}).to_csv(O + "/per_fpga_20seeds.csv", index=False)

A, Arows, B, Brows = [], [], [], []
for m in ("RVS", "SVTS"):
    h, o = P[H].mean(0), P[m].mean(0); w = wilcoxon(h, o); wins = int((h < o).sum())
    A.append(dict(comparison=f"vs {m}", n_pairs=1600, wins=wins, wins_pct=wins / 16, statistic=w.statistic, p=w.pvalue))
    e = int(np.floor(np.log10(w.pvalue)))
    Arows.append(rf"vs.\ {m} & 1,600 & {wins:,} ({wins / 16:.1f}\%) & {w.statistic:,.0f} & ${w.pvalue / 10**e:.2f}\times10^{{{e}}}$")
    ws = (P[H] < P[m]).sum(1) / 16; ps = [wilcoxon(P[H][i], P[m][i]).pvalue for i in range(len(SEEDS))]
    B.append(dict(comparison=f"vs {m}", wins_pct_mean=ws.mean(), wins_pct_min=ws.min(), wins_pct_max=ws.max(), largest_p=max(ps)))
    e = int(np.floor(np.log10(max(ps))))
    Brows.append(rf"vs.\ {m} & {ws.mean():.1f}\% & {ws.min():.1f}\% & {ws.max():.1f}\% & ${max(ps) / 10**e:.2f}\times10^{{{e}}}$")
pd.DataFrame(A).to_csv(O + "/wilcoxon_a_seed_averaged.csv", index=False)
pd.DataFrame(B).to_csv(O + "/wilcoxon_b_per_seed.csv", index=False)
table("wilcoxon_a_seed_averaged.tex", r"Comparison & $n$ pairs & HAZS wins & Wilcoxon stat & $p$-value", Arows, "lcccc")
table("wilcoxon_b_per_seed.tex", r"Comparison & Mean wins & Min wins & Max wins & Largest $p$-value", Brows, "lcccc")

S = pd.DataFrame({m: [load(m, s, "overall").iloc[0, 0] for s in SEEDS] for m in M}, index=pd.Index(SEEDS, name="seed"))
S.to_csv(O + "/per_seed_values.csv")
table("per_seed_values.tex", "Seed & RVS & SVTS & HAZS (Proposed)",
      [" & ".join([str(s)] + [f"{v:.4f}" for v in r]) for s, r in S.iterrows()] +
      [r"\midrule" + "\nMean & " + " & ".join(f"{v:.4f}" for v in S.mean()), "Std & " + " & ".join(f"{v:.4f}" for v in S.std())], "lccc")
