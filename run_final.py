"""Runs the three final experiments.

    python run_final.py smoke            tiny runs, only to check everything works
    python run_final.py change           Exp 1: changing maze + Dyna-Q+        (150 runs)
    python run_final.py severity         Exp 2: noise severity at gamma 0.95    (300 runs)
    python run_final.py fldial           Exp 3: memory dial on slippery FrozenLake (50 runs)
    python run_final.py all              all three, one after another

Optional last argument: number of workers, e.g.  python run_final.py change 3
Finished runs are skipped, so you can stop (Ctrl+C) and rerun at any time.
"""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from agents import train

# (tag, planning updates, model type, window size, Dyna-Q+ kappa)
Q_LEARNING = ("n0", 0, "last", None, 0.0)
DYNA_A = ("n20last", 20, "last", None, 0.0)
DYNA_B = ("n20counts", 20, "counts", None, 0.0)
DYNA_W5 = ("n20win5", 20, "window", 5, 0.0)
DYNA_PLUS = ("n20plus", 20, "last", None, 1e-4)     # kappa chosen in a 1-seed pilot (1e-3 broke learning)


def change_jobs():
    """Exp 1: the maze changes after 50k real steps (blocking maze, Sutton & Barto 8.3).
    Pairs (before -> after) are SimpleCrossingS9N1 layouts where the old route is blocked."""
    jobs = []
    pairs = [(4, 5), (5, 4), (0, 2)]
    variants = [Q_LEARNING, DYNA_A, DYNA_B, DYNA_W5, DYNA_PLUS]
    for noise, (before, after), v, seed in itertools.product([0.0, 0.2], pairs, variants, range(5)):
        tag, n, model, k, kappa = v
        jobs.append(dict(
            path=f"results_change/S9N1_L{before}to{after}_noise{noise}_{tag}_s{seed}.csv",
            task="SimpleCrossingS9N1", layout=before, n=n, model=model, k=k, kappa=kappa,
            seed=seed, gamma=0.95, noise=noise, slippery=False,
            total_steps=250_000, eval_every=2_500, eval_episodes=1 if noise == 0 else 20,
            switch_at=50_000, switch_layout=after))
    return jobs


def severity_jobs():
    """Exp 2: how heavy must noise be before Dyna-Q A fails, with gamma = 0.95?"""
    jobs = []
    variants = [Q_LEARNING, DYNA_A, DYNA_B, DYNA_W5]
    for noise, layout, v, seed in itertools.product([0.0, 0.2, 0.4, 0.6, 0.8], [0, 1, 2],
                                                    variants, range(5)):
        tag, n, model, k, kappa = v
        jobs.append(dict(
            path=f"results_severity/S9N1_noise{noise}_L{layout}_{tag}_s{seed}.csv",
            task="SimpleCrossingS9N1", layout=layout, n=n, model=model, k=k, kappa=kappa,
            seed=seed, gamma=0.95, noise=noise, slippery=False,
            total_steps=150_000, eval_every=3_000, eval_episodes=20,
            switch_at=None, switch_layout=None))
    return jobs


def fldial_jobs():
    """Exp 3: memory dial (last k outcomes) on slippery FrozenLake, gamma 0.99, n = 20.
    k = 1 (A) and k = all (B) already exist in results_stoch/ (seeds 0-9 are reused)."""
    jobs = []
    for k, seed in itertools.product([2, 5, 20, 50, 200], range(10)):
        jobs.append(dict(
            path=f"results_fldial/FrozenLake8x8_slippery_n20win{k}_s{seed}.csv",
            task="FrozenLake8x8", layout=0, n=20, model="window", k=k, kappa=0.0,
            seed=seed, gamma=0.99, noise=0.0, slippery=True,
            total_steps=500_000, eval_every=10_000, eval_episodes=50,
            switch_at=None, switch_layout=None))
    return jobs


def smoke_jobs():
    """One tiny run per experiment type, written to results_smoke_final/."""
    jobs = []
    for maker in (change_jobs, severity_jobs, fldial_jobs):
        for j in maker()[::37][:3]:
            j = dict(j)
            j["path"] = "results_smoke_final/" + os.path.basename(j["path"])
            j["total_steps"] = 6_000
            j["eval_every"] = 1_000
            j["eval_episodes"] = min(j["eval_episodes"], 3)
            if j["switch_at"] is not None:
                j["switch_at"] = 3_000
            jobs.append(j)
    return jobs


EXPERIMENTS = {"change": change_jobs, "severity": severity_jobs, "fldial": fldial_jobs,
               "smoke": smoke_jobs}


def run_job(j):
    rows = train(j["task"], layout_seed=j["layout"], n_planning=j["n"], seed=j["seed"],
                 total_steps=j["total_steps"], eval_every=j["eval_every"], gamma=j["gamma"],
                 noise=j["noise"], slippery=j["slippery"], model_type=j["model"],
                 model_window=j["k"], kappa=j["kappa"], eval_episodes=j["eval_episodes"],
                 switch_at=j["switch_at"], switch_layout=j["switch_layout"])
    tmp = j["path"] + ".tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, j["path"])     # a half-written file is never mistaken for a finished run
    return j["path"], rows[-1]["success_rate"]


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in list(EXPERIMENTS) + ["all"]:
        sys.exit(__doc__)
    names = ["change", "severity", "fldial"] if sys.argv[1] == "all" else [sys.argv[1]]
    workers = (int(sys.argv[2]) if len(sys.argv) > 2
               else max(1, min(6, (os.cpu_count() or 2) - 2)))

    todo = []
    for name in names:
        for j in EXPERIMENTS[name]():
            os.makedirs(os.path.dirname(j["path"]), exist_ok=True)
            if not os.path.exists(j["path"]):
                todo.append(j)
    print(f"{len(todo)} runs to do, using {workers} workers", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_job, j) for j in todo]
        for k, f in enumerate(as_completed(futures), 1):
            path, rate = f.result()
            print(f"[{k}/{len(todo)}] {path}  (last success rate {rate:.2f})", flush=True)
