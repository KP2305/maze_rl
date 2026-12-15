import itertools
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from agents import train

OUT = "results_gamma"
TASK = "SimpleCrossingS9N1"
GAMMA = 0.95
LAYOUTS = [0, 1, 2]
SEEDS = range(5)


def build_jobs():
    jobs = []
    # (a) noisy comparison: Q-learning, Dyna-Q A, Dyna-Q B
    for layout, (n, model), seed in itertools.product(
            LAYOUTS, [(0, "last"), (20, "last"), (20, "counts")], SEEDS):
        jobs.append(dict(exp="noisy", noise=0.2, eval_every=2_000, eval_episodes=20,
                         layout=layout, n=n, model=model, seed=seed))
    # (b) planning sweep without noise (diary model for n > 0)
    for layout, n, seed in itertools.product(LAYOUTS, [0, 1, 2, 5, 10, 20], SEEDS):
        jobs.append(dict(exp="sweep", noise=0.0, eval_every=1_000, eval_episodes=1,
                         layout=layout, n=n, model="last" if n == 0 else "counts", seed=seed))
    for j in jobs:
        j["path"] = f"{OUT}/{j['exp']}_noise{j['noise']}_L{j['layout']}_n{j['n']}{j['model']}_s{j['seed']}.csv"
    return jobs


def run_job(j):
    rows = train(TASK, layout_seed=j["layout"], n_planning=j["n"], seed=j["seed"],
                 total_steps=100_000, eval_every=j["eval_every"], noise=j["noise"],
                 model_type=j["model"], eval_episodes=j["eval_episodes"], gamma=GAMMA)
    tmp = j["path"] + ".tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, j["path"])
    return j["path"], rows[-1]["success_rate"]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    todo = [j for j in build_jobs() if not os.path.exists(j["path"])]
    workers = max(1, min(6, (os.cpu_count() or 2) - 2))
    print(f"{len(todo)} runs to do, using {workers} workers", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_job, j) for j in todo]
        for k, f in enumerate(as_completed(futures), 1):
            path, rate = f.result()
            print(f"[{k}/{len(todo)}] {path}  (last success rate {rate:.2f})", flush=True)