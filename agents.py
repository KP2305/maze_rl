import math
import time
from collections import defaultdict

import numpy as np

from envs import make_task


def pick_greedy(q_values, rng):
    """Best action; if several are tied, pick one of them at random."""
    best = np.flatnonzero(q_values == q_values.max())
    return int(rng.choice(best))


def evaluate_greedy(task, Q, n_episodes=1):
    """Run the learned policy with NO exploration for n_episodes.
    Returns (success_rate, mean number of actions in the successful episodes).
    Does not change Q."""
    wins, lengths = 0, []
    for _ in range(n_episodes):
        state = task.reset()
        steps = 0
        while True:
            q = Q.get(state)                  # .get() does not add new entries
            action = int(np.argmax(q)) if q is not None else 0
            state, reward, terminated, truncated = task.step(action)
            steps += 1
            if terminated:
                if reward > 0:                # reached the goal (not a hole)
                    wins += 1
                    lengths.append(steps)
                break
            if truncated:
                break
    mean_len = float(np.mean(lengths)) if lengths else np.nan
    return wins / n_episodes, mean_len


def train(task_name, layout_seed, n_planning, seed, total_steps, eval_every,
          alpha=0.1, gamma=0.99, epsilon=0.1, max_steps=None, return_q=False,
          noise=0.0, slippery=False, model_type="last", eval_episodes=1, model_window=None,
          switch_at=None, switch_layout=None, kappa=0.0):
    """Dyna-Q. With n_planning = 0 this is exactly plain Q-learning.
    model_type: "last"   -> remember only the latest outcome of each (state, action)
                "counts" -> remember every outcome seen (a diary) and replay random entries
                "window" -> remember the last model_window outcomes
    switch_at, switch_layout: after real step switch_at, the maze changes to layout
                switch_layout (changing-maze experiment). None = the maze never changes.
    kappa > 0:  Dyna-Q+ (Sutton & Barto, Section 8.3). Planning uses the reward
                r + kappa * sqrt(tau), where tau = real steps since (state, action) was
                last tried for real. Untried actions of visited states may be planned,
                with the model "stays in place, reward 0". Use with model_type="last"."""
    if model_type == "window" and not model_window:
        raise ValueError("model_type='window' needs model_window >= 1")
    if (switch_at is None) != (switch_layout is None):
        raise ValueError("give both switch_at and switch_layout, or neither")
    if kappa > 0 and model_type != "last":
        raise ValueError("Dyna-Q+ here is built on the last-outcome model (model_type='last')")

    rng = np.random.default_rng(seed)
    train_task = make_task(task_name, layout_seed, max_steps, noise, slippery, noise_seed=2 * seed + 1)
    eval_task = make_task(task_name, layout_seed, max_steps, noise, slippery, noise_seed=2 * seed + 2)
    n_actions = train_task.n_actions
    if n_planning == 0:
        variant = "Q-learning"
    elif kappa > 0:
        variant = "Dyna-Q+"
    elif model_type == "window":
        variant = f"Dyna-Q (window {model_window})"
    else:
        variant = f"Dyna-Q ({model_type})"

    Q = defaultdict(lambda: np.zeros(n_actions))  # the Q-table
    model = {}   # (state, action) -> list of outcomes (reward, next_state, terminated)
    seen = []    # every (state, action) pair in the model, for planning
    last_tried = {}                               # Dyna-Q+ only: (state, action) -> real step
    visited = set()                               # Dyna-Q+ only: states already given model entries
    rows = []
    first_goal_step = None                        # real step when the goal was first reached
    current_layout = layout_seed

    def add_untried(s, now):
        """Dyna-Q+: let planning consider actions never tried in state s."""
        if s in visited:
            return
        visited.add(s)
        for a in range(n_actions):
            if (s, a) not in model:
                model[(s, a)] = [(0.0, s, False)]
                seen.append((s, a))
                last_tried[(s, a)] = now

    train_time = 0.0                              # excludes evaluation time
    seg_start = time.perf_counter()
    state = train_task.reset()
    if kappa > 0:
        add_untried(state, 0)

    for step in range(1, total_steps + 1):
        # 1) choose an action (epsilon-greedy)
        if rng.random() < epsilon:
            action = int(rng.integers(n_actions))
        else:
            action = pick_greedy(Q[state], rng)

        # 2) take ONE real step
        next_state, reward, terminated, truncated = train_task.step(action)
        if terminated and reward > 0 and first_goal_step is None:
            first_goal_step = step

        # 3) Q-learning update (only a true ending zeroes the future value)
        future = 0.0 if terminated else gamma * Q[next_state].max()
        Q[state][action] += alpha * (reward + future - Q[state][action])

        # 4) update the model
        key = (state, action)
        outcome = (reward, next_state, terminated)
        if key not in model:
            model[key] = [outcome]
            seen.append(key)
        elif model_type == "last":
            model[key][0] = outcome               # overwrite with the latest
        else:
            model[key].append(outcome)            # add to the diary
            if model_type == "window" and len(model[key]) > model_window:
                model[key].pop(0)                 # forget the oldest outcome
        if kappa > 0:
            last_tried[key] = step
            if not terminated:
                add_untried(next_state, step)

        # 5) planning: n extra updates from remembered experience (no real steps)
        for _ in range(n_planning):
            ps, pa = seen[int(rng.integers(len(seen)))]
            outs = model[(ps, pa)]
            pr, pn, pterm = outs[0] if len(outs) == 1 else outs[int(rng.integers(len(outs)))]
            if kappa > 0:
                pr = pr + kappa * math.sqrt(step - last_tried[(ps, pa)])
            pfuture = 0.0 if pterm else gamma * Q[pn].max()
            Q[ps][pa] += alpha * (pr + pfuture - Q[ps][pa])

        # 6) next state (restart the episode if it ended)
        state = train_task.reset() if (terminated or truncated) else next_state

        # 7) every eval_every real steps, test the greedy policy
        if step % eval_every == 0:
            train_time += time.perf_counter() - seg_start
            rate, mean_len = evaluate_greedy(eval_task, Q, eval_episodes)
            row = {
                "task": task_name, "layout_seed": layout_seed,
                "n_planning": n_planning, "model_type": model_type, "variant": variant,
                "model_window": model_window,
                "noise": noise, "slippery": slippery, "seed": seed,
                "alpha": alpha, "gamma": gamma, "epsilon": epsilon,
                "step": step,
                "success_rate": rate,
                "success": rate == 1.0,           # kept so the old analyze.py still works
                "path_len": mean_len,
                "first_goal_step": first_goal_step if first_goal_step is not None else np.nan,
                "train_time": train_time,
            }
            if switch_at is not None or kappa > 0:   # extra columns only for the new experiments
                row.update(switch_at=switch_at, switch_layout=switch_layout,
                           layout_now=current_layout, kappa=kappa)
            rows.append(row)
            seg_start = time.perf_counter()

        # 8) changing maze: after this step (and its checkpoint), switch to the new layout
        if switch_at is not None and step == switch_at:
            train_task.set_layout(switch_layout)
            eval_task.set_layout(switch_layout)
            current_layout = switch_layout
            state = train_task.reset()                # start a fresh episode in the new maze

    return (rows, Q) if return_q else rows
