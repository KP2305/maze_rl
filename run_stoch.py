import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from agents import train

# How each stochastic domain is built, how long it trains, and how it is tested.
DOMAINS = {
    "FL": dict(task="FrozenLake8x8", slippery=True, noise=0.0, layouts=[0],
               total_steps=500_000, eval_every=10_000, eval_episodes=50),
    "S9": dict(task="SimpleCrossingS9N1", slippery=False, noise=0.2, layouts=[0, 1, 2],
               total_steps=100_000, eval_every=2_000, eval_episodes=20),
    "S11": dict(task="SimpleCrossingS11N5", slippery=False, noise=0.2, layouts=[0, 1, 2],
                total_steps=150_000, eval_every=3_000, eval_episodes=20),
}

# (planning updates, model type): Q-learning, Dyna-Q A (last outcome), Dyna-Q B (diary)
MAIN = [(0, "last"), (20, "last"), (20, "counts")]


def make_jobs(domain, variants, seeds, noise=None, alpha=0.1, eps=0.1):
    d = DOMAINS[domain]
    jobs = []
    for layout, (n, model), seed in itertools.product(d["layouts"], variants, seeds):
        jobs.append(dict(
            task=d["task"], slippery=d["slippery"],
            noise=d["noise"] if noise is None else noise,
            layout=layout, n=n, model=model, alpha=alpha, eps=eps, seed=seed,
            total_steps=d["total_steps"], eval_every=d["eval_every"],
            eval_episodes=d["eval_episodes"]))
    return jobs


def phase1():   # main comparison
    return (make_jobs("FL", MAIN, range(20)) + make_jobs("S9", MAIN, range(10))
            + make_jobs("S11", MAIN, range(10)))


def phase2():   # noise levels (0.2 already comes from phase 1)
    jobs = []
    for noise in [0.0, 0.1, 0.3]:
        jobs += make_jobs("S9", MAIN, range(5), noise=noise)
    return jobs


def phase3():   # learning-rate sensitivity (0.1 already comes from phase 1)
    jobs = []
    for alpha in [0.05, 0.3]:
        jobs += make_jobs("S9", MAIN, range(5), alpha=alpha)
    return jobs


def phase4():   # planning amount (n = 0 and 20 already come from phase 1)
    return make_jobs("S9", [(5, "last"), (5, "counts"), (50, "last"), (50, "counts")], range(5))


def smoke():    # tiny runs, only to check that everything works
    jobs = []
    for dom, d in DOMAINS.items():
        for j in make_jobs(dom, MAIN, [0]):
            if j["layout"] == d["layouts"][0]:
                j.update(total_steps=4_000, eval_every=1_000, eval_episodes=5)
                jobs.append(j)
    return jobs


PHASES = {"smoke": smoke, "1": phase1, "2": phase2, "3": phase3, "4": phase4}


def job_path(j, out):
    cond = "slippery" if j["slippery"] else f"noise{j['noise']}"
    return (f"{out}/{j['task']}_{cond}_L{j['layout']}_n{j['n']}{j['model']}"
            f"_a{j['alpha']}_e{j['eps']}_s{j['seed']}.csv")


def run_job(j):
    rows = train(j["task"], layout_seed=j["layout"], n_planning=j["n"], seed=j["seed"],
                 total_steps=j["total_steps"], eval_every=j["eval_every"],
                 alpha=j["alpha"], epsilon=j["eps"], noise=j["noise"],
                 slippery=j["slippery"], model_type=j["model"],
                 eval_episodes=j["eval_episodes"])
    tmp = j["path"] + ".tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, j["path"])   # a half-written file is never mistaken for a finished run
    return j["path"], rows[-1]["success_rate"]


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in PHASES:
        sys.exit("Usage: python run_stoch.py [smoke|1|2|3|4] [number_of_workers]")
    phase = sys.argv[1]
    out = "results_smoke" if phase == "smoke" else "results_stoch"
    os.makedirs(out, exist_ok=True)
    workers = (int(sys.argv[2]) if len(sys.argv) > 2
               else max(1, min(6, (os.cpu_count() or 2) - 2)))

    todo, seen = [], set()
    for j in PHASES[phase]():
        j["path"] = job_path(j, out)
        if j["path"] in seen or os.path.exists(j["path"]):
            continue
        seen.add(j["path"])
        todo.append(j)
    print(f"{len(todo)} runs to do, using {workers} workers", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_job, j) for j in todo]
        for k, f in enumerate(as_completed(futures), 1):
            path, last_rate = f.result()
            print(f"[{k}/{len(todo)}] {path}  (last success rate {last_rate:.2f})", flush=True)