# When Does Planning Help, and When Does It Break?

Code and results for my CS 5100 (Fall 2026) final project: a comparison of Q-learning and four
Dyna-Q variants on MiniGrid and Gymnasium benchmarks. The variants differ **only** in what the
model remembers about each (state, action) pair. The report (`report.pdf`) explains everything;
this file explains how to run the code.

## Methods

| Name in the report | Model remembers | Called in the code | Older scripts' label |
|---|---|---|---|
| Q-learning | no model (`n_planning=0`) | `n_planning=0` | `Q-learning` |
| Dyna-Last | the latest outcome | `model_type="last"` | `A-last`, `A` |
| Dyna-All | every outcome | `model_type="counts"` | `B-counts`, `B`, diary |
| Dyna-Window-k | the last k outcomes | `model_type="window"`, `model_window=k` | `window k` |
| Dyna-Q+ | latest outcome + bonus κ√τ | `model_type="last"`, `kappa=1e-4` | `Dyna-Q+` |

## Setup (Python 3.10 or newer)

```
python -m venv venv
venv\Scripts\activate             # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python run_one.py                 # quick check, about 30 s
```
`run_one.py` should print first success at step 10000 (Q-learning) and 2000 (Dyna-Q).

## Code

| File | Contents |
|---|---|
| `envs.py` | The environments: MiniGrid mazes (state = x, y, direction; optional action noise; layout switch for the changing maze) and FrozenLake 8x8 |
| `agents.py` | `train()`: one function for Q-learning and every Dyna-Q variant (Algorithm 2 in the report), and the greedy test |
| `plot_style.py` | Method names and colors for the newer figures |
| `make_figures.py` | Rebuilds the report's figures into `figures_report/` |

## Reproducing the experiments

Every run is seeded, so it reproduces exactly. All raw results are included, so each
`analyze_*.py` script can be run directly without rerunning the experiments.

| Study (report Table 4) | Run | Analyze | Results / figures |
|---|---|---|---|
| 1 Deterministic | `run_experiments.py` | `analyze.py` | `results/` |
| 2 Noise (incl. noise, α, n sweeps) | `run_stoch.py` | `analyze_stoch.py` | `results_stoch/`, `figures_stoch/` |
| 3 Memory dial | `run_window.py` | `analyze_window.py` | `results_window/`, `figures_stoch/` |
| 4 More domains | `run_domains.py` | `analyze_domains.py` | `results_domains/`, `figures_domains/` |
| 5 Planning budget | `run_sweep.py` | `analyze_sweep.py` | `results_sweep/`, `figures_sweep/` |
| 6 Discount | `run_gamma.py`, `run_gamma2.py` | `analyze_gamma.py`, `analyze_gamma2.py` | `results_gamma/`, `results_gamma2/` |
| 7 Noise severity | `python run_final.py severity` | `analyze_severity.py` | `results_severity/`, `figures_severity/` |
| 8 FrozenLake memory dial | `python run_final.py fldial` | `analyze_fldial.py` | `results_fldial/`, `figures_fldial/` |
| 9 Changing maze | `python run_final.py change` | `analyze_change.py` | `results_change/`, `figures_change/` |

`run_final.py smoke` runs tiny versions of studies 7 to 9 to check that everything works.
Finished runs are skipped, so any runner can be stopped and restarted.

## Checks and diagnostics

These are the checks described in the report's section "Making each method work well":

| Script | Purpose |
|---|---|
| `test_env.py`, `check_domains.py` | Layouts are fixed across resets, and the goal is reachable |
| `pilot.py`, `pilot_stoch.py`, `pilot_lava11.py` | One-seed pilots used to choose budgets and step limits |
| `check_alpha.py`, `check_gamma.py` | Sensitivity checks for the step size and the discount |
| `diagnose_loop.py` | Traces greedy policies step by step to find the looping failures |
| `demo.py` | Saves an animation of a learned policy (`results/demo.gif`) |
