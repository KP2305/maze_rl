import glob

import numpy as np
import pandas as pd


def load(pattern):
    return pd.concat([pd.read_csv(f) for f in glob.glob(pattern)], ignore_index=True)


new = load("results_gamma/*.csv")
new["exp"] = np.where(new.noise == 0.2, "noisy", "sweep")

old_n = load("results_stoch/SimpleCrossingS9N1_noise0.2_*_a0.1_e0.1_s*.csv")
old_n = old_n[(old_n.seed < 5) & old_n.n_planning.isin([0, 20])].copy()
old_n["exp"] = "noisy"

old_s = load("results_sweep/SimpleCrossingS9N1_*.csv")
old_s = old_s[old_s.n_planning.isin([0, 1, 2, 5, 10, 20])].copy()
old_s["exp"] = "sweep"

df = pd.concat([new, old_n, old_s], ignore_index=True)


def label(n, m):
    if n == 0:
        return "Q-learning (n=0)"
    return f"Dyna-Q {'A' if m == 'last' else 'B'} n={n}"


df["label"] = [label(n, m) for n, m in zip(df.n_planning, df.model_type)]

KEY = ["exp", "label", "gamma", "layout_seed", "seed"]
recs = []
for key, g in df.groupby(KEY):
    g = g.sort_values("step")
    roll = pd.Series(g["success_rate"].values).rolling(4).mean().values
    hit = np.flatnonzero(roll >= 0.9)
    r = dict(zip(KEY, key))
    r.update(final=g["success_rate"].tail(5).mean(), n_planning=int(g["n_planning"].iloc[0]),
             learned_at=g["step"].values[hit[0] - 3] if len(hit) else np.nan)
    recs.append(r)
runs = pd.DataFrame(recs)

rows = []
for (exp, lab, gamma), g in runs.groupby(["exp", "label", "gamma"]):
    med = g["learned_at"].fillna(np.inf).median()
    rows.append(dict(exp=exp, variant=lab, n=g.n_planning.iloc[0], gamma=gamma, runs=len(g),
                     final_success=round(g.final.mean(), 2),
                     failing_at_end=f"{int((g.final < 0.5).sum())}/{len(g)}",
                     median_steps_to_learn="never" if np.isinf(med) else int(med)))
table = pd.DataFrame(rows).sort_values(["exp", "n", "variant", "gamma"]).drop(columns="n")
print(table.to_string(index=False))
table.to_csv("results_gamma/summary_gamma.csv", index=False)