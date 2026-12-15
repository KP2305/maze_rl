"""Exp 1 analysis: what happens to each method when the maze changes?

    python analyze_change.py

Per run it measures:
  before      success just before the switch (last 4 checkpoints before it)
  just_after  success in the first 10,000 steps after the switch
  recovered   steps after the switch until a 4-checkpoint rolling mean reaches 0.9
              (fixed target, the same for every method; 'never' if not within budget)
  final       success over the last 5 checkpoints
  auc_after   mean success over everything after the switch (speed + quality together)
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import COLORS, ORDER, label

FOLDER = sys.argv[1] if len(sys.argv) > 1 else "results_change"
OUT = "figures_change"
TARGET = 0.9
rng = np.random.default_rng(0)
os.makedirs(OUT, exist_ok=True)

files = glob.glob(f"{FOLDER}/*.csv")
if not files:
    sys.exit(f"No result files found in {FOLDER}/")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df["method"] = [label(n, m, k, kap) for n, m, k, kap in
                zip(df.n_planning, df.model_type, df.model_window, df.kappa)]
df["pair"] = df.layout_seed.astype(int).astype(str) + "->" + df.switch_layout.astype(int).astype(str)

recs = []
for (noise, pair, method, seed), g in df.groupby(["noise", "pair", "method", "seed"]):
    g = g.sort_values("step")
    sw = int(g.switch_at.iloc[0])
    before = g[g.step <= sw]
    after = g[g.step > sw]
    rates = after.success_rate.values
    roll = pd.Series(rates).rolling(4).mean().values
    hit = np.flatnonzero(roll >= TARGET)
    recovered = (after.step.values[hit[0] - 3] - sw) if len(hit) else np.nan
    recs.append(dict(noise=noise, pair=pair, method=method, seed=seed,
                     before=before.success_rate.tail(4).mean(),
                     just_after=after[after.step <= sw + 10_000].success_rate.mean(),
                     recovered=recovered, final=after.success_rate.tail(5).mean(),
                     auc_after=rates.mean(), budget_after=int(after.step.max() - sw),
                     x=g.step.values - sw, rates=g.success_rate.values))
runs = pd.DataFrame(recs)


def boot_ci(x, n_boot=2000):
    x = np.asarray(x, dtype=float)
    m = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def table(d, by):
    rows = []
    for key, g in d.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        lo, hi = boot_ci(g.auc_after)
        med = g.recovered.fillna(np.inf).median()
        rows.append({**dict(zip(by, key)), "runs": len(g),
                     "before": round(g.before.mean(), 2),
                     "just_after": round(g.just_after.mean(), 2),
                     "recovered": f"{int(g.recovered.notna().sum())}/{len(g)}",
                     "median_steps_to_recover": "never" if np.isinf(med) else int(med),
                     "final": round(g.final.mean(), 2),
                     "auc_after [95% CI]": f"{g.auc_after.mean():.2f} [{lo:.2f}, {hi:.2f}]"})
    t = pd.DataFrame(rows)
    t["_o"] = t.method.map({m: i for i, m in enumerate(ORDER)})
    return t.sort_values([c for c in by if c != "method"] + ["_o"]).drop(columns="_o")


overall = table(runs, ["noise", "method"])
print("=== CHANGING MAZE: pooled over 3 layout pairs x 5 seeds ===")
print(overall.to_string(index=False))
overall.to_csv(f"{OUT}/summary_change.csv", index=False)

by_pair = table(runs, ["noise", "pair", "method"])
print("\n=== BY LAYOUT PAIR ===")
print(by_pair.to_string(index=False))
by_pair.to_csv(f"{OUT}/summary_change_by_pair.csv", index=False)

# learning curves around the switch (x = steps relative to the switch)
for noise, gn in runs.groupby("noise"):
    plt.figure(figsize=(10, 4.5))
    for method in ORDER:
        g = gn[gn.method == method]
        if g.empty:
            continue
        M = np.vstack(g.rates.values)
        x = g.x.iloc[0]
        m = M.mean(axis=0)
        se = M.std(axis=0, ddof=1) / np.sqrt(len(M))
        plt.plot(x, m, color=COLORS[method], label=f"{method} ({len(M)} runs)", lw=2,
                 ls="--" if method == "Q-learning" else "-")
        plt.fill_between(x, np.clip(m - 1.96 * se, 0, 1), np.clip(m + 1.96 * se, 0, 1),
                         color=COLORS[method], alpha=0.15)
    plt.axvline(0, color="black", ls="--", lw=1)
    plt.text(0, 1.07, " maze changes", va="bottom", fontsize=10)
    plt.xlabel("real environment steps relative to the maze change", fontsize=12)
    plt.ylabel("success rate of the greedy policy", fontsize=12)
    plt.title(f"Changing maze (SimpleCrossing 9x9, noise {noise}, gamma 0.95)", fontsize=12)
    plt.ylim(0, 1.12)
    plt.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    plt.tight_layout()
    plt.savefig(f"{OUT}/curve_change_noise{noise}.png", dpi=200)
plt.close("all")
print(f"\nFigures saved in {OUT}/")
