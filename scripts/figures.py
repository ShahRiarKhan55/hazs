"""Paper figures from the outputs of the run and table scripts.
Usage: python scripts/figures.py [grid_search convergence per_fpga regressors cross_dataset]"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nbload
from config import OUT_DIR, SEEDS_CONVERGENCE, SEEDS_GRID

H = os.path.join(OUT_DIR, "figures")
STYLE = {"RVS": ("#E74C3C", "o", 1.4), "SVTS": ("#2ECC71", "s", 1.4), "HAZS (Proposed)": ("#9B59B6", "^", 2.4)}


def save(fig, name, dpi, **kw):
    for e in ("pdf", "png"):
        fig.savefig(f"{H}/{name}.{e}", dpi=dpi, **kw)
    plt.close(fig)


def grid_table():
    key = ["SVTS_pct", "alpha", "beta"]
    T = pd.DataFrame({s: pd.read_csv(f"{OUT_DIR}/grid/seed{s}/svts_sde_split_grid.csv").set_index(key).Delta for s in SEEDS_GRID})
    return pd.DataFrame({"mean": T.mean(axis=1), "std": T.std(axis=1, ddof=1)}).reset_index()


def convergence_curves():
    def curve(seed):
        d = pd.read_csv(f"{OUT_DIR}/convergence/convergence_per_fpga_seed{seed}.csv")
        d = d[d.num_paths >= d.num_paths.max() * 0.9]
        return d.groupby(["Method", "n_pts"]).Delta.mean()

    return pd.DataFrame({s: curve(s) for s in SEEDS_CONVERGENCE}).reset_index()


def grid_search():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "custom",
                         "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic",
                         "mathtext.bf": "Times New Roman:bold", "pdf.fonttype": 42})
    d = grid_table()
    d["SVTS_pts"] = (d.SVTS_pct / 10 * 317).round().astype(int)
    configs = [(1.0, 0.0, "#9E9E9E", "o", "--", 1.4, r"$\alpha=1.0,\ \beta=0.0$"),
               (0.7, 0.3, "#2980B9", "s", "--", 1.6, r"$\alpha=0.7,\ \beta=0.3$"),
               (0.5, 0.5, "#8E44AD", "^", "-", 2.5, r"$\alpha=0.5,\ \beta=0.5$  (Proposed)"),
               (0.3, 0.7, "#E07B18", "D", "--", 1.6, r"$\alpha=0.3,\ \beta=0.7$"),
               (0.0, 1.0, "#27AE60", "v", "--", 1.4, r"$\alpha=0.0,\ \beta=1.0$")]
    fig, ax = plt.subplots(figsize=(8, 5))
    for a, b, color, marker, ls, lw, label in configs:
        s = d[(d.alpha == a) & (d.beta == b)].sort_values("SVTS_pts")
        main = (a, b) == (0.5, 0.5)
        ax.plot(s.SVTS_pts, s["mean"], color=color, marker=marker, linestyle=ls, linewidth=lw,
                markersize=8 if main else 5, label=label, zorder=6 if main else 3)
        ax.fill_between(s.SVTS_pts, s["mean"] - s["std"], s["mean"] + s["std"], color=color, alpha=0.15, linewidth=0)
    p = d[(d.alpha == 0.5) & (d.beta == 0.5) & (d.SVTS_pct == 3)].iloc[0]
    ax.scatter(p.SVTS_pts, p["mean"], color="#8E44AD", s=180, zorder=10, marker="*", edgecolors="black", linewidths=0.8)
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks([int(k / 10 * 317) for k in range(1, 10)])
    ax2.set_xticklabels([f"{k}%" for k in range(1, 10)], fontsize=9)
    ax2.set_xlabel("SVAS% of total budget  (AEZ% = 10% − SVAS%)", fontsize=10)
    ax.set_xlabel("Training points", fontsize=11)
    ax.set_ylabel(r"Mean $\bar{\delta}$", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "svas_aez_split_delta", 200, bbox_inches="tight")


def convergence():
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["pdf.fonttype"] = 42
    d = convergence_curves()
    seeds = SEEDS_CONVERGENCE
    fig, ax = plt.subplots(figsize=(12, 5))
    for raw, name in {"RVS": "RVS", "SVTS": "SVTS", "HAZS": "HAZS (Proposed)"}.items():
        s = d[d.Method == raw].sort_values("n_pts")
        assert len(s) == 10
        mu, sd = s[seeds].mean(axis=1), s[seeds].std(axis=1, ddof=1)
        c, m, lw = STYLE[name]
        ax.plot(s.n_pts, mu, marker=m, color=c, linestyle="--", markersize=5, linewidth=lw, label=name,
                zorder=5 if "HAZS" in name else 3)
        ax.fill_between(s.n_pts, mu - sd, mu + sd, color=c, alpha=0.15)
    ax.set_xlabel("Training points", fontsize=12)
    ax.set_ylabel(r"Mean prediction error $\bar{\delta}$", fontsize=12)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "fpga_convergence_summary_styled", 300, bbox_inches="tight")


def per_fpga():
    plt.rcParams.update({"font.family": "Times New Roman", "font.serif": ["Times New Roman"],
                         "mathtext.fontset": "stix", "axes.unicode_minus": False, "pdf.fonttype": 42})
    d = pd.read_csv(f"{OUT_DIR}/paper/per_fpga_20seeds.csv").sort_values("FPGA")
    assert len(d) == 50
    fig, ax = plt.subplots(figsize=(12, 5))
    for name, (c, m, lw) in STYLE.items():
        ax.plot(d.FPGA, d[name.split()[0] + "_mean"], color=c, marker=m, linestyle="--", linewidth=lw,
                markersize=4, label=name, zorder=5 if "HAZS" in name else 3)
    ax.set_xlabel("FPGA Index", fontsize=12)
    ax.set_ylabel(r"Per-FPGA Mean $\bar{\delta}$", fontsize=12)
    ax.set_title(r"Per-FPGA Mean Prediction Error ($\bar{\delta}$), All 50 FPGAs, All Methods", fontsize=11)
    ax.set_xlim(1, 51)
    ax.set_xticks(range(0, 51, 5))
    ax.set_ylim(0.062, 0.173)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "per_fpga_delta", 200, bbox_inches="tight")


def regressors():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42})
    methods = ["RVS", "SVTS", "HAZS"]
    mean = pd.read_csv(f"{OUT_DIR}/regressors/summary.csv", index_col=0)["mean"]
    series = [("GPR", "gpr", "^", "#9B59B6"), ("DGP", "dgp", "s", "#3498DB"), ("SVR", "svr", "o", "#2ECC71"), ("MLP", "mlp", "D", "#E74C3C")]
    fig, ax = plt.subplots(figsize=(6, 4))
    top = 0
    for i, (name, key, marker, color) in enumerate(series):
        y = [mean[f"{key}_{m}"] for m in methods]
        top = max(top, *y)
        ax.scatter([x + (i - 1.5) * 0.12 for x in range(3)], y, marker=marker, s=45, c=color, label=name)
    ax.set_yscale("log")
    ax.set_yticks([0.08, 0.16, 0.32, 0.64], ["0.08", "0.16", "0.32", "0.64"])
    ax.minorticks_off()
    ax.set_ylim(0.06, 1.08 * top)
    ax.set_xticks(range(3), methods)
    ax.set_ylabel(r"Mean prediction error $\bar{\delta}$")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Regressor", loc="upper right")
    fig.tight_layout()
    save(fig, "regressor_comparison", 300)


def cross_dataset():
    a = pd.read_csv(f"{OUT_DIR}/paper/table1_overall.csv").set_index("Method")
    g = pd.read_csv(f"{OUT_DIR}/host2018/per_seed.csv").groupby("method")[["overall", "std"]].mean()
    M = [
        ("RVS", "RVS", "RVS", "#E74C3C", "o", "--", 2.0, -0.05),
        ("SVTS", "SVTS", "SVTS", "#27AE60", "s", "--", 2.0, 0.0),
        ("HAZS (Proposed)", "HAZS (Proposed)", "HAZS", "#8E44AD", "^", "-", 3.0, 0.05)]
    mean = {k[0]: [a.loc[k[1], "Mean_mean"], g.loc[k[2], "overall"]] for k in M}
    std = {k[0]: [a.loc[k[1], "Std_mean"], g.loc[k[2], "std"]] for k in M}
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                         "pdf.fonttype": 42, "font.size": 10})
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    for label, _, _, color, marker, ls, lw, dx in M:
        x = [0 + dx, 1 + dx]
        ax.errorbar(x, mean[label], yerr=std[label], color=color, marker=marker, markersize=8, linestyle=ls,
                    linewidth=lw, capsize=5, capthick=1.5, label=label)
        ax.text(-0.12, mean[label][0], f"{mean[label][0]:.4f}", color=color, ha="right", va="center")
        ax.text(1.12, mean[label][1], f"{mean[label][1]:.4f}", color=color, ha="left", va="center")
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0.06, 0.21)
    ax.set_xticks([0, 1], ["Dataset A\nArtix-7 (50 FPGAs)", "Dataset B\nHOST2018 (217 FPGAs)"])
    ax.set_ylabel(r"Normalized prediction error $\bar{\delta}$")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    save(fig, "cross_dataset_comparison", 300)


if __name__ == "__main__":
    os.makedirs(H, exist_ok=True)
    for name in sys.argv[1:] or ["grid_search", "convergence", "per_fpga", "regressors", "cross_dataset"]:
        plt.rcdefaults()
        globals()[name]()
        print(name, "done")
