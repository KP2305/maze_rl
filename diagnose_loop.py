import numpy as np

from agents import train
from envs import make_task


def greedy_trace(task, Q, max_len=40):
    state = task.reset()
    trace = []
    for _ in range(max_len):
        q = Q.get(state)
        action = int(np.argmax(q)) if q is not None else 0
        trace.append((state, action, None if q is None else [round(float(v), 3) for v in q]))
        state, reward, terminated, truncated = task.step(action)
        if terminated or truncated:
            trace.append(("END", bool(terminated and reward > 0)))
            break
    return trace


for layout in [0, 1, 2]:
    for seed in range(5):
        rows, Q = train("SimpleCrossingS9N1", layout, n_planning=2, seed=seed,
                        total_steps=100_000, eval_every=1_000, model_type="counts",
                        eval_episodes=1, return_q=True)
        last5 = [bool(r["success"]) for r in rows[-5:]]
        trace = greedy_trace(make_task("SimpleCrossingS9N1", layout), Q)
        ok = trace[-1][0] == "END" and trace[-1][1]
        print(f"layout {layout} seed {seed}: last 5 checkpoints {last5} | "
              f"final greedy run reaches goal: {ok}", flush=True)
        if not ok:
            for t in trace[:12]:
                print("    ", t)