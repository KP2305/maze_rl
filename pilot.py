import os
import time

import pandas as pd

from agents import train
from envs import make_task

os.makedirs("results/pilot", exist_ok=True)

# (task, layout seed, step limit; None means the benchmark's default)
PILOTS = [
    ("SimpleCrossingS11N5", 0, None),
    ("FourRooms", 0, 400),
]
PLANNING = [0, 20]
SEED = 0
TOTAL_STEPS = 300_000
EVAL_EVERY = 5_000


def find_goal(u):
    for x in range(u.width):
        for y in range(u.height):
            obj = u.grid.get(x, y)
            if obj is not None and obj.type == "goal":
                return (x, y)
    return None


def describe(task, layout, max_steps):
    t = make_task(task, layout, max_steps)
    s1 = t.reset()
    g1 = find_goal(t.u)
    s2 = t.reset()
    g2 = find_goal(t.u)
    print(f"\n{task} (layout {layout}): grid {t.u.width}x{t.u.height}, "
          f"start (x,y,dir)={s1}, goal={g1}, step limit={t.max_steps}, "
          f"same on reset: {s1 == s2 and g1 == g2}")


for task, layout, max_steps in PILOTS:
    describe(task, layout, max_steps)
    for n in PLANNING:
        t0 = time.perf_counter()
        rows = train(task, layout_seed=layout, n_planning=n, seed=SEED,
                     total_steps=TOTAL_STEPS, eval_every=EVAL_EVERY,
                     max_steps=max_steps)
        df = pd.DataFrame(rows)
        df.to_csv(f"results/pilot/{task}_n{n}.csv", index=False)

        ok = df[df["success"]]
        first = int(ok["step"].iloc[0]) if len(ok) else None
        best = ok["path_len"].min() if len(ok) else None
        print(f"  planning={n:>2} | first success: {first} | "
              f"successes in last 10 checks: {int(df['success'].tail(10).sum())}/10 | "
              f"shortest path seen: {best} | final path: {df['path_len'].iloc[-1]} | "
              f"train time: {df['train_time'].iloc[-1]:.0f}s | "
              f"wall time: {time.perf_counter() - t0:.0f}s", flush=True)