import gymnasium as gym
import minigrid  # type: ignore  # registers the MiniGrid environments
import numpy as np
from PIL import Image

from agents import train
from envs import MINIGRID_IDS

TASK = "SimpleCrossingS9N1"
LAYOUT = 0          # which maze
N_PLANNING = 20     # Dyna-Q planning updates (0 = plain Q-learning)
SEED = 0            # the agent's luck
STEPS = 30_000      # how long to train before the demo

# 1) Train the agent and get its Q-table back
rows, Q = train(TASK, LAYOUT, N_PLANNING, SEED, total_steps=STEPS,
                eval_every=1_000, return_q=True)

# 2) Replay the learned (greedy) policy in an environment that can draw frames
env = gym.make(MINIGRID_IDS[TASK], render_mode="rgb_array")
u = env.unwrapped
env.reset(seed=LAYOUT)               # same maze the agent trained on
frames = [env.render()]

reached_goal, steps = False, 0
for _ in range(u.max_steps):
    state = (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir))
    q = Q.get(state)
    action = int(np.argmax(q)) if q is not None else 0
    _, reward, terminated, truncated, _ = env.step(action)
    steps += 1
    frames.append(env.render())
    if terminated:
        reached_goal = reward > 0
        break
    if truncated:
        break

print(f"Reached goal: {reached_goal} | actions used: {steps}")

# 3) Save as an animated GIF
imgs = [Image.fromarray(f) for f in frames]
imgs[0].save("results/demo.gif", save_all=True, append_images=imgs[1:],
             duration=250, loop=0)   # 250 ms per frame
print("Saved results/demo.gif")