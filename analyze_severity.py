"""Exp 2 analysis: how heavy must the noise be before each Dyna-Q model fails (gamma 0.95)?

    python analyze_severity.py

With noise p, MiniGrid replaces the chosen action by a random one of the 3 actions, so the
intended outcome still happens with probability 1 - 2p/3. (Slippery FrozenLake: 1/3.)
Success saturates near 1.0 at mild noise, so path length is reported too.
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import COLORS, ORDER, label

FOLDER = sys.argv[1] if len(sys.argv) > 1 else "results_severity"
OUT = "figures_severity"
rng = np.random.default_rng(0)
os.makedirs(OUT, exist_ok=True)

files = glob.glob(f"{FOLDER}/*.csv")
if not files:
    sys.exit(f"No result files found in {FOLDER}/")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df["method"] = [label(n, m, k) for n, m, k in zip(df.n_planning, df.model_type, df.model_window)]

recs = []
for (noise, layout, method, seed), g in df.groupby(["noise", "layout_seed", "method", "seed"]):
    g = g.sort_values("step")
    roll = pd.Series(g.success_rate.values).rolling(4).mean().values
    hit = np.flatnonzero(roll >= 0.9)
    recs.append(dict(noise=noise, layout=layout, method=method, seed=seed,
                     final=g.success_rate.tail(5).mean(),
                     path=np.nanmean(g.path_len.tail(5).values) if g.path_len.tail(5).notna().any() else np.nan,
                     auc=g.success_rate.mean(),
                     learned_at=g.step.values[hit[0] - 3] if len(hit) else np.nan))
runs = pd.DataFrame(recs)
runs["p_intended"] = 1 - 2 * runs.noise / 3


def boot_ci(x, n_boot=2000):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    m = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


rows = []
for (noise, method), g in runs.groupby(["noise", "method"]):
    lo, hi = boot_ci(g.final)
    med = g.learned_at.fillna(np.inf).median()
    rows.append(dict(noise=noise, p_intended=round(1 - 2 * noise / 3, 2), method=method,
                     runs=len(g), final_success=f"{g.final.mean():.2f} [{lo:.2f}, {hi:.2f}]",
                     collapsed=f"{int((g.final < 0.5).sum())}/{len(g)}",
                     mean_path_len=round(g.path.mean(), 1),
                     auc=round(g.auc.mean(), 2),
                     median_steps_to_0_9="never" if np.isinf(med) else int(med)))
t = pd.DataFrame(rows)
t["_o"] = t.method.map({m: i for i, m in enumerate(ORDER)})
t = t.sort_values(["noise", "_o"]).drop(columns="_o")
print("=== NOISE SEVERITY (SimpleCrossing 9x9, gamma 0.95, n = 20, 3 layouts x 5 seeds) ===")
print(t.to_string(index=False))
t.to_csv(f"{OUT}/summary_severity.csv", index=False)

# two panels: final success and path length against the chance the intended move happens
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for method in ORDER:
    g = runs[runs.method == method]
    if g.empty:
        continue
    xs, ms, los, his, ps = [], [], [], [], []
    for p, gp in g.groupby("p_intended"):
        lo, hi = boot_ci(gp.final)
        xs.append(p)
        ms.append(gp.final.mean())
        los.append(lo)
        his.append(hi)
        ps.append(gp.path.mean())
    ms = np.array(ms)
    axes[0].errorbar(xs, ms, yerr=[ms - np.array(los), np.array(his) - ms], marker="o",
                     capsize=3, color=COLORS[method], label=method, lw=2)
    axes[1].plot(xs, ps, marker="o", color=COLORS[method], label=method, lw=2)
for ax in axes:
    ax.set_xlabel("chance the intended move happens (1 - 2p/3)", fontsize=11)
    ax.invert_xaxis()                       # left = no noise, right = heavy noise
axes[0].set_ylabel("final success rate", fontsize=11)
axes[0].set_ylim(0, 1.05)
axes[1].set_ylabel("mean path length of successful episodes", fontsize=11)
axes[0].legend(fontsize=9)
fig.suptitle("Noise severity (SimpleCrossing 9x9, gamma 0.95)", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUT}/severity.png", dpi=200)
plt.close("all")
print(f"\nFigure saved in {OUT}/")
