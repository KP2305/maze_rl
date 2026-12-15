import itertools
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from agents import train

OUT = "results_gamma2"
GAMMA = 0.95
VARIANTS = [(0, "last"), (20, "last"), (20, "counts")]   # Q-learning, Dyna-Q A, Dyna-Q B
DOMAINS = {
    "FL":      dict(task="FrozenLake8x8",      slippery=True,  noise=0.0, layouts=[0],
                    seeds=range(10), total_steps=500_000, eval_every=10_000, eval_episodes=50),
    "S11":     dict(task="SimpleCrossingS11N5", slippery=False, noise=0.2, layouts=[0, 1, 2],
                    seeds=range(5), total_steps=150_000, eval_every=3_000, eval_episodes=20),
    "Lava9":   dict(task="LavaCrossingS9N1",   slippery=False, noise=0.2, layouts=[0, 1, 2],
                    seeds=range(5), total_steps=100_000, eval_every=2_000, eval_episodes=20),
    "Empty16": dict(task="Empty16x16",         slippery=False, noise=0.2, layouts=[0],
                    seeds=range(10), total_steps=100_000, eval_every=5_000, eval_episodes=10),
}


def run_job(j):
    rows = train(j["task"], layout_seed=j["layout"], n_planning=j["n"], seed=j["seed"],
                 total_steps=j["total_steps"], eval_every=j["eval_every"],
                 noise=j["noise"], slippery=j["slippery"], model_type=j["model"],
                 eval_episodes=j["eval_episodes"], gamma=GAMMA)
    tmp = j["path"] + ".tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, j["path"])
    return j["path"], rows[-1]["success_rate"]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    todo = []
    for d in DOMAINS.values():
        for layout, (n, model), seed in itertools.product(d["layouts"], VARIANTS, d["seeds"]):
            cond = "slippery" if d["slippery"] else f"noise{d['noise']}"
            path = f"{OUT}/{d['task']}_{cond}_L{layout}_n{n}{model}_s{seed}.csv"
            if not os.path.exists(path):
                todo.append(dict(d, layout=layout, n=n, model=model, seed=seed, path=path))
    workers = max(1, min(6, (os.cpu_count() or 2) - 2))
    print(f"{len(todo)} runs to do, using {workers} workers", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_job, j) for j in todo]
        for k, f in enumerate(as_completed(futures), 1):
            path, rate = f.result()
            print(f"[{k}/{len(todo)}] {path}  (last success rate {rate:.2f})", flush=True)