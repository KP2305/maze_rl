import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

files = glob.glob("results/*_L*_n*_s*.csv")   # skips test_*.csv and the pilot folder
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

# Reference length = best successful path found on each maze
ref = (df[df["success"]].groupby(["task", "layout_seed"])["path_len"]
       .min().rename("ref_len").reset_index())
df = df.merge(ref, on=["task", "layout_seed"], how="left")
df["good"] = df["success"] & (df["path_len"] <= 1.1 * df["ref_len"])

# One row per run: when did it learn (4 good checkpoints in a row)?
records = []
for (task, layout, n, seed), g in df.groupby(["task", "layout_seed", "n_planning", "seed"]):
    g = g.sort_values("step")
    ok = g["good"].values
    learned_at, time_at = np.nan, np.nan
    for i in range(len(ok) - 3):
        if ok[i:i + 4].all():
            learned_at = g["step"].iloc[i]
            time_at = g["train_time"].iloc[i]
            break
    records.append({"task": task, "layout_seed": layout, "n_planning": n, "seed": seed,
                    "steps_to_learn": learned_at, "time_to_learn": time_at,
                    "final_good": bool(g["good"].iloc[-1]),
                    "final_path": g["path_len"].iloc[-1], "ref_len": g["ref_len"].iloc[0]})
runs = pd.DataFrame(records)
runs.to_csv("results/runs_summary.csv", index=False)


def learned_count(s):
    return f"{int(s.notna().sum())}/{len(s)}"


def median_all_runs(s):
    """Median where runs that never learned count as 'infinitely slow'."""
    m = s.fillna(np.inf).median()
    return ">budget" if np.isinf(m) else int(m)


# 1) Overall summary
summary = runs.groupby(["task", "n_planning"]).agg(
    learned_runs=("steps_to_learn", learned_count),
    median_steps_all_runs=("steps_to_learn", median_all_runs),
    median_steps_learners_only=("steps_to_learn", "median"),
    median_time_learners_only_s=("time_to_learn", "median"),
    still_good_at_end=("final_good", "mean"),
).round(2)
print("\n=== OVERALL ===")
print(summary.to_string())
summary.to_csv("results/summary.csv")

# 2) Fraction of runs that have learned by a given number of real steps
milestones = [10_000, 25_000, 50_000, 100_000]
rows = []
for (task, n), g in runs.groupby(["task", "n_planning"]):
    r = {"task": task, "n_planning": n}
    for m in milestones:
        r[f"by_{m // 1000}k"] = round((g["steps_to_learn"] <= m).mean(), 2)
    rows.append(r)
milestone_table = pd.DataFrame(rows).set_index(["task", "n_planning"])
print("\n=== FRACTION OF RUNS THAT HAVE LEARNED BY N REAL STEPS ===")
print(milestone_table.to_string())
milestone_table.to_csv("results/milestones.csv")

# 3) Per-layout breakdown
by_layout = runs.groupby(["task", "layout_seed", "n_planning"]).agg(
    learned_runs=("steps_to_learn", learned_count),
    median_steps_learners_only=("steps_to_learn", "median"),
    still_good_at_end=("final_good", "mean"),
    best_path_length=("ref_len", "first"),
).round(2)
print("\n=== BY LAYOUT ===")
print(by_layout.to_string())
by_layout.to_csv("results/summary_by_layout.csv")

# 4) Learning curves
for task, d in df.groupby("task"):
    curve = d.groupby(["n_planning", "step"])["good"].mean().unstack("n_planning")
    ax = curve.plot(figsize=(7, 4))
    ax.set_xlabel("real environment steps")
    ax.set_ylabel("fraction of runs with a near-optimal greedy path")
    ax.set_title(task)
    ax.legend(title="planning updates")
    plt.tight_layout()
    plt.savefig(f"results/curve_{task}.png", dpi=150)
plt.show()