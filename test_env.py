import random
import numpy as np
import gymnasium as gym
import minigrid  # registers the MiniGrid environments

# ---- MiniGrid test ----
env = gym.make("MiniGrid-SimpleCrossingS9N1-v0")
obs, info = env.reset(seed=0)
u = env.unwrapped

print("Start position:", tuple(int(v) for v in u.agent_pos))
print("Start direction:", u.agent_dir)
print("Action space:", env.action_space)
print("Max steps per episode:", u.max_steps)

# Does the same seed give the same maze?
layout_1 = u.grid.encode().copy()
env.reset(seed=0)
layout_2 = u.grid.encode().copy()
print("Same maze with same seed?", np.array_equal(layout_1, layout_2))

# Random agent: only use actions 0 (turn left), 1 (turn right), 2 (forward)
env.reset(seed=0)
for t in range(300):
    action = random.choice([0, 1, 2])
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print(f"Episode ended at step {t+1}: terminated={terminated}, truncated={truncated}, reward={reward}")
        break

# ---- FrozenLake test ----
fl = gym.make("FrozenLake-v1", map_name="8x8", is_slippery=False)
state, _ = fl.reset(seed=0)
print("FrozenLake number of states:", fl.observation_space.n)
print("FrozenLake number of actions:", fl.action_space.n)