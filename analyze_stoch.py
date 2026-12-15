import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STUDY = sys.argv[1] if len(sys.argv) > 1 else "1"
rng = np.random.default_rng(0)
os.makedirs("figures_stoch", exist_ok=True)

files = glob.glob("results_stoch/*_a*_e*_s*.csv")
if not files:
    sys.exit("No result files found in results_stoch/")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

# ---------- one row per run ----------
KEY = ["task", "slippery", "noise", "layout_seed", "n_planning", "model_type",
       "alpha", "epsilon", "seed"]
recs = []
for key, g in df.groupby(KEY):
    g = g.sort_values("step")
    r = dict(zip(KEY, key))
    r.update(final_success=g["success_rate"].tail(5).mean(),
             auc=g["success_rate"].mean(),
             first_goal=g["first_goal_step"].iloc[-1],
             steps=g["step"].values, rates=g["success_rate"].values)
    recs.append(r)
runs = pd.DataFrame(recs)
runs["cond"] = np.where(runs["slippery"], "slippery", "noise" + runs["noise"].astype(str))
runs["domain"] = runs["task"].str.replace("SimpleCrossing", "", regex=False) + " " + runs["cond"]


def label(r):
    if r["n_planning"] == 0:
        return "Q-learning"
    m = "A-last" if r["model_type"] == "last" else "B-counts"
    return f"Dyna-Q {m} n={r['n_planning']}"


runs["label"] = runs.apply(label, axis=1)

# ---------- the fixed "learned" rule ----------
# target = 90% of the best variant's mean final success on the same maze
# (default alpha/epsilon, n in {0, 20} only)
grp = ["task", "slippery", "noise", "layout_seed"]
base = runs[(runs.alpha == 0.1) & (runs.epsilon == 0.1) & runs.n_planning.isin([0, 20])]
best = (base.groupby(grp + ["n_planning", "model_type"])["final_success"].mean()
        .groupby(grp).max().rename("best_final").reset_index())
best["tau"] = 0.9 * best["best_final"]
runs = runs.merge(best[grp + ["tau"]], on=grp, how="left")


def learned_at(steps, rates, tau):
    if not tau > 0:
        return np.nan
    roll = pd.Series(rates).rolling(4).mean().values
    hit = np.flatnonzero(roll >= tau)
    return steps[hit[0] - 3] if len(hit) else np.nan


runs["learned_at"] = [learned_at(r.steps, r.rates, r.tau) for r in runs.itertuples()]
runs["gap"] = runs["learned_at"] - runs["first_goal"]   # steps from first goal to learned


# ---------- which runs belong to which study ----------
def pick(study):
    d = runs
    if study == "1":
        return d[(d.alpha == 0.1) & (d.epsilon == 0.1) & d.n_planning.isin([0, 20])
                 & (d.slippery | (d.noise == 0.2))]
    s = d[(d.task == "SimpleCrossingS9N1") & (d.seed < 5)]
    if study == "2":
        return s[(s.alpha == 0.1) & (s.epsilon == 0.1) & s.n_planning.isin([0, 20])]
    if study == "3":
        return s[(s.noise == 0.2) & (s.epsilon == 0.1) & s.n_planning.isin([0, 20])]
    if study == "4":
        return s[(s.noise == 0.2) & (s.alpha == 0.1) & (s.epsilon == 0.1)]
    sys.exit("Study must be 1, 2, 3 or 4")


def boot_ci(x, n_boot=2000):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def summarize(d, by):
    rows = []
    for key, g in d.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        lo, hi = boot_ci(g["final_success"])
        lo2, hi2 = boot_ci(g["auc"])
        med = g["learned_at"].fillna(np.inf).median()
        gap = g["gap"].dropna()
        fg = g["first_goal"].dropna()
        rows.append({
            **dict(zip(by, key)),
            "runs": len(g),
            "final_success [95% CI]": f"{g.final_success.mean():.2f} [{lo:.2f}, {hi:.2f}]",
            "auc [95% CI]": f"{g.auc.mean():.2f} [{lo2:.2f}, {hi2:.2f}]",
            "learned": f"{int(g.learned_at.notna().sum())}/{len(g)}",
            "median_steps_to_learn": "never" if np.isinf(med) else int(med),
            "median_first_goal": int(fg.median()) if len(fg) else "never",
            "median_gap_learners": int(gap.median()) if len(gap) else "n/a",
        })
    return pd.DataFrame(rows)


def curve_plot(d, by, tag):
    for key, gd in d.groupby(by):
        plt.figure(figsize=(7, 4))
        for lab, g in gd.groupby("label"):
            M = np.vstack(g["rates"].values)
            x = g["steps"].iloc[0]
            m = M.mean(axis=0)
            se = M.std(axis=0, ddof=1) / np.sqrt(len(M))
            plt.plot(x, m, label=f"{lab} ({len(M)} runs)")
            plt.fill_between(x, m - 1.96 * se, m + 1.96 * se, alpha=0.2)
        plt.xlabel("real environment steps")
        plt.ylabel("success rate of the greedy policy")
        plt.title(str(key))
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(f"figures_stoch/study{STUDY}_{tag}_{str(key).replace(' ', '_')}.png", dpi=150)


def sweep_plot(d, xcol, xlabel, tag):
    plt.figure(figsize=(6, 4))
    for lab, gl in d.groupby("label"):
        xs, ms, los, his = [], [], [], []
        for x, g in gl.groupby(xcol):
            lo, hi = boot_ci(g["final_success"])
            xs.append(x)
            ms.append(g["final_success"].mean())
            los.append(lo)
            his.append(hi)
        ms = np.array(ms)
        plt.errorbar(xs, ms, yerr=[ms - np.array(los), np.array(his) - ms],
                     marker="o", capsize=3, label=lab)
    plt.xlabel(xlabel)
    plt.ylabel("final success rate")
    plt.ylim(0, 1.05)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"figures_stoch/study{STUDY}_{tag}.png", dpi=150)


# ---------- run the chosen study ----------
d = pick(STUDY)
by = {"1": ["domain", "label"], "2": ["domain", "label"],
      "3": ["alpha", "label"], "4": ["label"]}[STUDY]

print("\n=== TARGET SUCCESS RATE (tau) PER MAZE ===")
print(best.round(2).to_string())
print(f"\n=== STUDY {STUDY} ===")
table = summarize(d, by)
print(table.to_string(index=False))
table.to_csv(f"figures_stoch/summary_study{STUDY}.csv", index=False)

if STUDY in ("1", "2", "4"):
    curve_plot(d, "domain", "curve")
if STUDY == "3":
    curve_plot(d, "alpha", "curve")
if STUDY == "2":
    sweep_plot(d, "noise", "noise level", "success_vs_noise")
if STUDY == "3":
    sweep_plot(d, "alpha", "learning rate alpha", "success_vs_alpha")
if STUDY == "4":
    q = d[d.n_planning == 0]
    fam = []
    for name, m in [("Dyna-Q A (last outcome)", "last"), ("Dyna-Q B (diary)", "counts")]:
        part = pd.concat([d[(d.model_type == m) & (d.n_planning > 0)], q])
        fam.append(part.assign(label=name))
    sweep_plot(pd.concat(fam), "n_planning", "planning updates per real step", "success_vs_planning")
plt.close("all")