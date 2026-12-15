import itertools
import os

import pandas as pd

from agents import train

os.makedirs("results", exist_ok=True)

TASKS = {
    # already finished: the existing files are skipped automatically
    "SimpleCrossingS9N1": dict(layouts=[0, 1, 2], total_steps=100_000,
                               eval_every=1_000, max_steps=None),
    # quick ones first, so you get early results
    "FrozenLake8x8": dict(layouts=[0], total_steps=100_000,
                          eval_every=1_000, max_steps=None),
    "SimpleCrossingS11N5": dict(layouts=[0, 1, 2], total_steps=200_000,
                                eval_every=2_000, max_steps=None),
    "FourRooms": dict(layouts=[0, 1, 2], total_steps=200_000,
                      eval_every=2_000, max_steps=400),
}
PLANNING = [0, 5, 20]
SEEDS = range(10)

for task, cfg in TASKS.items():
    for layout, n, seed in itertools.product(cfg["layouts"], PLANNING, SEEDS):
        path = f"results/{task}_L{layout}_n{n}_s{seed}.csv"
        if os.path.exists(path):          # lets you stop and restart safely
            continue
        rows = train(task, layout_seed=layout, n_planning=n, seed=seed,
                     total_steps=cfg["total_steps"],
                     eval_every=cfg["eval_every"], max_steps=cfg["max_steps"])
        pd.DataFrame(rows).to_csv(path, index=False)
        print("done", path, flush=True)