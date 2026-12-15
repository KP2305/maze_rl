import glob

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)


def load(pattern):
    return pd.concat([pd.read_csv(f) for f in glob.glob(pattern)], ignore_index=True)


new = load("results_gamma2/*.csv")
old = pd.concat([load("results_stoch/*_a*_e*_s*.csv"),
                 load("results_domains/*_L*_n*_s*.csv")], ignore_index=True)
old = old[(old.gamma == 0.99) & (old.alpha == 0.1) & (old.epsilon == 0.1)]
old = old[old.n_planning.isin([0, 20])]

# which old runs match the new setups: domain, noise or slippery, and the same seeds
SEEDS = {"FrozenLake8x8": 10, "SimpleCrossingS11N5": 5, "LavaCrossingS9N1": 5, "Empty16x16": 10}
keep = []
for task, n_seeds in SEEDS.items():
    d = old[(old.task == task) & (old.seed < n_seeds)]
    d = d[d.slippery.astype(bool)] if task == "FrozenLake8x8" else d[(d.noise == 0.2) & ~d.slippery.astype(bool)]
    keep.append(d)
df = pd.concat([new] + keep, ignore_index=True)


def label(n, m):
    if n == 0:
        return "Q-learning"
    return "Dyna-Q A (last)" if m == "last" else "Dyna-Q B (diary)"


df["variant"] = [label(n, m) for n, m in zip(df.n_planning, df.model_type)]

KEY = ["task", "variant", "gamma", "layout_seed", "seed"]
runs = (df.sort_values("step").groupby(KEY)["success_rate"]
        .apply(lambda s: s.tail(5).mean()).rename("final").reset_index())


def boot_ci(x, n_boot=2000):
    x = np.asarray(x, dtype=float)
    m = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


rows = []
for (task, variant, gamma), g in runs.groupby(["task", "variant", "gamma"]):
    lo, hi = boot_ci(g["final"])
    rows.append(dict(task=task, variant=variant, gamma=gamma, runs=len(g),
                     final_success=f"{g.final.mean():.2f} [{lo:.2f}, {hi:.2f}]",
                     below_half=f"{int((g.final < 0.5).sum())}/{len(g)}"))
table = pd.DataFrame(rows).sort_values(["task", "variant", "gamma"])
print(table.to_string(index=False))
table.to_csv("results_gamma2/summary_gamma2.csv", index=False)
print("\nNote: the best achievable success on slippery FrozenLake is about 0.55, "
      "so 'below_half' is not meaningful there; compare the final_success values.")