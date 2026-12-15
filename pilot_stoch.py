import os
import time

import pandas as pd

from agents import train

os.makedirs("results_stoch/pilot", exist_ok=True)

DOMAINS = [
    dict(tag="FrozenLake-slippery", task="FrozenLake8x8", slippery=True, noise=0.0),
    dict(tag="S9N1-noise0.2", task="SimpleCrossingS9N1", slippery=False, noise=0.2),
]
VARIANTS = [(0, "last"), (20, "last"), (20, "counts")]   # Q-learning, Dyna-Q A, Dyna-Q B
TOTAL_STEPS = 100_000
EVAL_EVERY = 2_000
EVAL_EPISODES = 20

for d in DOMAINS:
    print(f"\n{d['tag']}")
    for n, mtype in VARIANTS:
        t0 = time.perf_counter()
        rows = train(d["task"], layout_seed=0, n_planning=n, seed=0,
                     total_steps=TOTAL_STEPS, eval_every=EVAL_EVERY,
                     slippery=d["slippery"], noise=d["noise"],
                     model_type=mtype, eval_episodes=EVAL_EPISODES)
        df = pd.DataFrame(rows)
        df.to_csv(f"results_stoch/pilot/{d['tag']}_n{n}_{mtype}.csv", index=False)

        first_goal = df["first_goal_step"].iloc[-1]
        print(f"  {df['variant'].iloc[0]:<20} | first goal at step: {first_goal} | "
              f"success rate, last 5 checks: {df['success_rate'].tail(5).mean():.2f} | "
              f"best check: {df['success_rate'].max():.2f} | "
              f"mean path (last check): {df['path_len'].iloc[-1]:.1f} | "
              f"train {df['train_time'].iloc[-1]:.0f}s | wall {time.perf_counter() - t0:.0f}s",
              flush=True)