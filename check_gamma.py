import numpy as np

from agents import train

for gamma in [0.99, 0.95]:
    finals = []
    for layout in [0, 1, 2]:
        for seed in range(5):
            rows = train("SimpleCrossingS9N1", layout, n_planning=2, seed=seed,
                         total_steps=100_000, eval_every=1_000, model_type="counts",
                         eval_episodes=1, gamma=gamma)
            finals.append(np.mean([r["success_rate"] for r in rows[-5:]]))
    print(f"gamma={gamma}: final success {np.mean(finals):.2f} "
          f"({sum(f < 0.5 for f in finals)}/{len(finals)} runs failing at the end)", flush=True)