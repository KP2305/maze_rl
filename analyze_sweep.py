import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("figures_sweep", exist_ok=True)
files = glob.glob("results_sweep/*_L*_n*_s*.csv")
if not files:
    raise SystemExit("No result files found in results_sweep/")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

KEY = ["task", "layout_seed", "n_planning", "seed"]
recs = []
for key, g in df.groupby(KEY):
    g = g.sort_values("step")
    r = dict(zip(KEY, key))
    r.update(final=g["success_rate"].tail(5).mean(),
             budget=int(g["step"].max()),
             steps=g["step"].values, rates=g["success_rate"].values)
    recs.append(r)
runs = pd.DataFrame(recs)

# fixed rule: target = 90% of the best setting's mean final success on the same maze
grp = ["task", "layout_seed"]
best = (runs.groupby(grp + ["n_planning"])["final"].mean().groupby(grp).max()
        .rename("best").reset_index())
runs = runs.merge(best, on=grp)
runs["tau"] = 0.9 * runs["best"]


def learned_at(steps, rates, tau):
    if not tau > 0:
        return np.nan
    roll = pd.Series(rates).rolling(4).mean().values
    hit = np.flatnonzero(roll >= tau)
    return steps[hit[0] - 3] if len(hit) else np.nan


runs["learned_at"] = [learned_at(r.steps, r.rates, r.tau) for r in runs.itertuples()]
runs["updates"] = runs["learned_at"] * (1 + runs["n_planning"])   # real + planning updates

rows = []
for (task, n), g in runs.groupby(["task", "n_planning"]):
    med_steps = g["learned_at"].fillna(np.inf).median()
    med_upd = g["updates"].fillna(np.inf).median()
    rows.append(dict(task=task, n_planning=n, runs=len(g),
                     learned=f"{int(g.learned_at.notna().sum())}/{len(g)}",
                     median_real_steps="never" if np.isinf(med_steps) else int(med_steps),
                     median_total_updates="never" if np.isinf(med_upd) else int(med_upd),
                     final_success=round(g.final.mean(), 2)))
table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv("figures_sweep/summary_sweep.csv", index=False)

# plots (runs that never learned count as the full budget, so medians are capped)
for col, ylabel, name in [("learned_at", "real steps to learn", "real_steps"),
                          ("updates", "total updates to learn", "total_updates")]:
    plt.figure(figsize=(6, 4))
    for task, gt in runs.groupby("task"):
        ns = sorted(gt.n_planning.unique())
        med, lo, hi = [], [], []
        for n in ns:
            g = gt[gt.n_planning == n]
            cap = g["budget"] * (1 + n) if col == "updates" else g["budget"]
            v = g[col].fillna(cap)
            med.append(v.median())
            lo.append(v.quantile(0.25))
            hi.append(v.quantile(0.75))
        med, lo, hi = np.array(med), np.array(lo), np.array(hi)
        plt.errorbar(range(len(ns)), med, yerr=[med - lo, hi - med], marker="o", capsize=3, label=task)
    plt.xticks(range(len(ns)), [str(n) for n in ns])
    plt.yscale("log")
    plt.xlabel("planning updates per real step (n)")
    plt.ylabel(ylabel + " (median, IQR)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"figures_sweep/{name}.png", dpi=150)
plt.close("all")