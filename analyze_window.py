import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
os.makedirs("figures_stoch", exist_ok=True)

win = pd.concat([pd.read_csv(f) for f in glob.glob("results_window/*.csv")], ignore_index=True)
ref = pd.concat([pd.read_csv(f) for f in
                 glob.glob("results_stoch/SimpleCrossingS9N1_noise0.2_*_a0.1_e0.1_s*.csv")],
                ignore_index=True)
ref = ref[(ref.seed < 5) & ref.n_planning.isin([0, 20])].copy()

ref["label"] = np.where(ref.n_planning == 0, "Q-learning",
                        np.where(ref.model_type == "last",
                                 "A: last outcome (k=1)", "B: full diary (k=all)"))
win["label"] = "window k=" + win["model_window"].astype(int).astype(str)
cols = ["label", "layout_seed", "seed", "step", "success_rate"]
df = pd.concat([ref[cols], win[cols]], ignore_index=True)


def boot_ci(x, n_boot=2000):
    x = np.asarray(x, dtype=float)
    m = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


rows = []
for (lab, layout, seed), g in df.groupby(["label", "layout_seed", "seed"]):
    g = g.sort_values("step")
    rows.append(dict(label=lab, layout=layout, seed=seed,
                     final=g["success_rate"].tail(5).mean(),
                     auc=g["success_rate"].mean()))
runs = pd.DataFrame(rows)

order = ["Q-learning", "A: last outcome (k=1)", "window k=1", "window k=2",
         "window k=5", "window k=20", "B: full diary (k=all)"]
out = []
for lab in order:
    g = runs[runs.label == lab]
    if g.empty:
        continue
    lo, hi = boot_ci(g["final"])
    lo2, hi2 = boot_ci(g["auc"])
    out.append(dict(variant=lab, runs=len(g),
                    final_success=f"{g.final.mean():.2f} [{lo:.2f}, {hi:.2f}]",
                    auc=f"{g.auc.mean():.2f} [{lo2:.2f}, {hi2:.2f}]",
                    runs_collapsed=f"{int((g.final < 0.5).sum())}/{len(g)}"))
table = pd.DataFrame(out)
print(table.to_string(index=False))
table.to_csv("figures_stoch/summary_window.csv", index=False)

# sanity check: a window of 1 must reproduce version A exactly
a = runs[runs.label == "A: last outcome (k=1)"].set_index(["layout", "seed"])["final"]
k1 = runs[runs.label == "window k=1"].set_index(["layout", "seed"])["final"]
print("\nwindow k=1 reproduces A exactly:",
      bool(np.allclose(a.reindex(k1.index).values, k1.values)))

# plot: final success against memory size
dial = ["A: last outcome (k=1)", "window k=2", "window k=5", "window k=20",
        "B: full diary (k=all)"]
ticks = ["1 (A)", "2", "5", "20", "all (B)"]
ms, los, his = [], [], []
for lab in dial:
    x = runs[runs.label == lab]["final"].values
    lo, hi = boot_ci(x)
    ms.append(x.mean())
    los.append(lo)
    his.append(hi)
ms = np.array(ms)
plt.figure(figsize=(6, 4))
plt.errorbar(range(len(dial)), ms, yerr=[ms - np.array(los), np.array(his) - ms],
             marker="o", capsize=3, label="Dyna-Q, n=20")
plt.axhline(runs[runs.label == "Q-learning"]["final"].mean(), linestyle="--",
            color="gray", label="Q-learning")
plt.xticks(range(len(dial)), ticks)
plt.xlabel("outcomes remembered per state-action (k)")
plt.ylabel("final success rate")
plt.title("S9N1, noise 0.2")
plt.ylim(0, 1.05)
plt.legend()
plt.tight_layout()
plt.savefig("figures_stoch/window_dial.png", dpi=150)
plt.close("all")