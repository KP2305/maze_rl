import os
import time

import pandas as pd

from agents import train

os.makedirs("results_domains/pilot", exist_ok=True)
TASK = "LavaCrossingS11N5"

for n, mtype in [(0, "last"), (20, "last"), (20, "counts")]:
    t0 = time.perf_counter()
    rows = train(TASK, layout_seed=0, n_planning=n, seed=0, total_steps=300_000,
                 eval_every=5_000, eval_episodes=20, model_type=mtype)
    df = pd.DataFrame(rows)
    df.to_csv(f"results_domains/pilot/{TASK}_n{n}_{mtype}.csv", index=False)
    print(f"{df['variant'].iloc[0]:<20} | first goal at step: {df['first_goal_step'].iloc[-1]} | "
          f"success rate, last 5 checks: {df['success_rate'].tail(5).mean():.2f} | "
          f"best check: {df['success_rate'].max():.2f} | "
          f"wall {time.perf_counter() - t0:.0f}s", flush=True)