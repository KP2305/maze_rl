import itertools
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from agents import train

OUT = "results_window"
TASK = "SimpleCrossingS9N1"
WINDOWS = [1, 2, 5, 20]
LAYOUTS = [0, 1, 2]
SEEDS = range(5)


def run_job(j):
    rows = train(TASK, layout_seed=j["layout"], n_planning=20, seed=j["seed"],
                 total_steps=100_000, eval_every=2_000, noise=0.2,
                 model_type="window", model_window=j["k"], eval_episodes=20)
    tmp = j["path"] + ".tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, j["path"])
    return j["path"], rows[-1]["success_rate"]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    todo = []
    for k, layout, seed in itertools.product(WINDOWS, LAYOUTS, SEEDS):
        path = f"{OUT}/window_k{k}_L{layout}_s{seed}.csv"
        if not os.path.exists(path):
            todo.append(dict(k=k, layout=layout, seed=seed, path=path))
    workers = max(1, min(6, (os.cpu_count() or 2) - 2))
    print(f"{len(todo)} runs to do, using {workers} workers", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_job, j) for j in todo]
        for n, f in enumerate(as_completed(futures), 1):
            path, rate = f.result()
            print(f"[{n}/{len(todo)}] {path}  (last success rate {rate:.2f})", flush=True)