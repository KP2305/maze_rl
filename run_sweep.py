import itertools
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from agents import train

OUT = "results_sweep"
DOMAINS = {
    "FL":      dict(task="FrozenLake8x8",      layouts=[0],       seeds=range(10), eval_every=1_000),
    "Empty16": dict(task="Empty16x16",         layouts=[0],       seeds=range(10), eval_every=1_000),
    "S9":      dict(task="SimpleCrossingS9N1", layouts=[0, 1, 2], seeds=range(5),  eval_every=1_000),
}
PLANNING = [0, 1, 2, 5, 10, 20, 50, 100]
TOTAL_STEPS = 100_000


def run_job(j):
    rows = train(j["task"], layout_seed=j["layout"], n_planning=j["n"], seed=j["seed"],
                 total_steps=TOTAL_STEPS, eval_every=j["eval_every"], noise=0.0,
                 model_type="last" if j["n"] == 0 else "counts", eval_episodes=1)
    tmp = j["path"] + ".tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, j["path"])
    return j["path"], rows[-1]["success_rate"]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    todo = []
    for d in DOMAINS.values():
        for layout, n, seed in itertools.product(d["layouts"], PLANNING, d["seeds"]):
            path = f"{OUT}/{d['task']}_L{layout}_n{n}_s{seed}.csv"
            if not os.path.exists(path):
                todo.append(dict(task=d["task"], layout=layout, n=n, seed=seed,
                                 eval_every=d["eval_every"], path=path))
    workers = max(1, min(6, (os.cpu_count() or 2) - 2))
    print(f"{len(todo)} runs to do, using {workers} workers", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_job, j) for j in todo]
        for k, f in enumerate(as_completed(futures), 1):
            path, rate = f.result()
            print(f"[{k}/{len(todo)}] {path}  (last success rate {rate:.2f})", flush=True)