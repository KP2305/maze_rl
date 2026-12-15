"""Exp 3 analysis: how much model memory does slippery FrozenLake need?

    python analyze_fldial.py

New runs: window k = 2, 5, 20, 50, 200 (results_fldial/). Reused from results_stoch/ with the
same seeds 0-9: Q-learning, Dyna-Last (k = 1) and Dyna-All (k = all). gamma 0.99, n = 20.
The best success we observed on slippery FrozenLake is about 0.55, not 1.0.
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import COLORS

FOLDER = sys.argv[1] if len(sys.argv) > 1 else "results_fldial"
OUT = "figures_fldial"
rng = np.random.default_rng(0)
os.makedirs(OUT, exist_ok=True)

files = glob.glob(f"{FOLDER}/*.csv")
if not files:
    sys.exit(f"No result files found in {FOLDER}/")
new = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
old = pd.concat([pd.read_csv(f) for f in
                 glob.glob("results_stoch/FrozenLake8x8_slippery_L0_n*_a0.1_e0.1_s*.csv")],
                ignore_index=True)
old = old[(old.seed < 10) & old.n_planning.isin([0, 20])]


def name(r):
    if r.n_planning == 0:
        return "Q-learning"
    if r.model_type == "last":
        return "k=1 (Last)"
    if r.model_type == "counts":
        return "k=all (All)"
    return f"k={int(r.model_window)}"


df = pd.concat([old, new], ignore_index=True)
df["variant"] = [name(r) for r in df.itertuples()]
runs = (df.sort_values("step").groupby(["variant", "seed"])
        .agg(final=("success_rate", lambda s: s.tail(5).mean()),
             auc=("success_rate", "mean")).reset_index())


def boot_ci(x, n_boot=2000):
    x = np.asarray(x, dtype=float)
    m = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


dial = ["k=1 (Last)", "k=2", "k=5", "k=20", "k=50", "k=200", "k=all (All)"]
order = ["Q-learning"] + dial
rows = []
for v in order:
    g = runs[runs.variant == v]
    if g.empty:
        continue
    lo, hi = boot_ci(g.final)
    lo2, hi2 = boot_ci(g.auc)
    rows.append(dict(variant=v, runs=len(g), final_success=f"{g.final.mean():.2f} [{lo:.2f}, {hi:.2f}]",
                     auc=f"{g.auc.mean():.2f} [{lo2:.2f}, {hi2:.2f}]"))
t = pd.DataFrame(rows)
print("=== MEMORY DIAL, SLIPPERY FROZENLAKE (gamma 0.99, n = 20, 10 seeds) ===")
print(t.to_string(index=False))
t.to_csv(f"{OUT}/summary_fldial.csv", index=False)

present = [v for v in dial if v in set(runs.variant)]
ms, los, his = [], [], []
for v in present:
    x = runs[runs.variant == v].final.values
    lo, hi = boot_ci(x)
    ms.append(x.mean())
    los.append(lo)
    his.append(hi)
ms = np.array(ms)
plt.figure(figsize=(7, 4.2))
plt.errorbar(range(len(present)), ms, yerr=[ms - np.array(los), np.array(his) - ms],
             marker="o", capsize=3, color=COLORS["Dyna-Window-5"], lw=2, label="Dyna-Q, memory k (n=20)")
if (runs.variant == "Q-learning").any():
    plt.axhline(runs[runs.variant == "Q-learning"].final.mean(), ls="--",
                color=COLORS["Q-learning"], label="Q-learning")
plt.xticks(range(len(present)), [v.replace("k=", "") for v in present])
plt.xlabel("outcomes remembered per state-action (k)", fontsize=12)
plt.ylabel("final success rate", fontsize=12)
plt.title("Slippery FrozenLake 8x8 (best observed about 0.55)", fontsize=12)
plt.ylim(0, 0.7)
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/fldial.png", dpi=200)
plt.close("all")
print(f"\nFigure saved in {OUT}/")
