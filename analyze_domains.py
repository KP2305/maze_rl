import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
os.makedirs("figures_domains", exist_ok=True)

files = glob.glob("results_domains/*_L*_n*_s*.csv")
if not files:
    raise SystemExit("No result files found in results_domains/")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def label(n, m):
    if n == 0:
        return "Q-learning"
    return "Dyna-Q A (last)" if m == "last" else "Dyna-Q B (diary)"


df["label"] = [label(n, m) for n, m in zip(df.n_planning, df.model_type)]

KEY = ["task", "noise", "layout_seed", "label", "seed"]
recs = []
for key, g in df.groupby(KEY):
    g = g.sort_values("step")
    r = dict(zip(KEY, key))
    r.update(final=g["success_rate"].tail(5).mean(), auc=g["success_rate"].mean(),
             first_goal=g["first_goal_step"].iloc[-1],
             steps=g["step"].values, rates=g["success_rate"].values)
    recs.append(r)
runs = pd.DataFrame(recs)

# fixed "learned" rule: target = 90% of the best variant's mean final success on the same maze and noise
grp = ["task", "noise", "layout_seed"]
best = (runs.groupby(grp + ["label"])["final"].mean().groupby(grp).max()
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


def boot_ci(x, n_boot=2000):
    x = np.asarray(x, dtype=float)
    m = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


rows = []
for (task, noise, lab), g in runs.groupby(["task", "noise", "label"]):
    lo, hi = boot_ci(g["final"])
    lo2, hi2 = boot_ci(g["auc"])
    med = g["learned_at"].fillna(np.inf).median()
    fg = g["first_goal"].dropna()
    rows.append(dict(task=task, noise=noise, variant=lab, runs=len(g),
                     final_success=f"{g.final.mean():.2f} [{lo:.2f}, {hi:.2f}]",
                     auc=f"{g.auc.mean():.2f} [{lo2:.2f}, {hi2:.2f}]",
                     collapsed=f"{int((g.final < 0.5).sum())}/{len(g)}",
                     learned=f"{int(g.learned_at.notna().sum())}/{len(g)}",
                     median_steps_to_learn="never" if np.isinf(med) else int(med),
                     median_first_goal=int(fg.median()) if len(fg) else "never"))
table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv("figures_domains/summary_domains.csv", index=False)

# learning curves: mean over layouts and seeds, bands clipped to [0, 1]
for (task, noise), gd in runs.groupby(["task", "noise"]):
    plt.figure(figsize=(7, 4))
    for lab, g in gd.groupby("label"):
        M = np.vstack(g["rates"].values)
        x = g["steps"].iloc[0]
        m = M.mean(axis=0)
        se = M.std(axis=0, ddof=1) / np.sqrt(len(M))
        plt.plot(x, m, label=f"{lab} ({len(M)} runs)")
        plt.fill_between(x, np.clip(m - 1.96 * se, 0, 1), np.clip(m + 1.96 * se, 0, 1), alpha=0.2)
    plt.xlabel("real environment steps")
    plt.ylabel("success rate of the greedy policy")
    plt.title(f"{task}, noise {noise}")
    plt.ylim(0, 1.05)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"figures_domains/curve_{task}_noise{noise}.png", dpi=150)
plt.close("all")