import os

import pandas as pd

from agents import train

TASK = "SimpleCrossingS9N1"
os.makedirs("results", exist_ok=True)

for n in [0, 20]:
    rows = train(TASK, layout_seed=0, n_planning=n, seed=0,
                 total_steps=100_000, eval_every=1_000)
    df = pd.DataFrame(rows)
    df.to_csv(f"results/test_n{n}.csv", index=False)

    ok = df[df["success"]]
    first = int(ok["step"].iloc[0]) if len(ok) else None
    print(f"planning={n:>2} | first success at step: {first} | "
          f"success in last 10 checks: {df['success'].tail(10).sum()}/10 | "
          f"final path length: {df['path_len'].iloc[-1]} | "
          f"train time: {df['train_time'].iloc[-1]:.1f}s")