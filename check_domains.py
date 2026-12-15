import random

import gymnasium as gym
import minigrid  # type: ignore  # registers the MiniGrid environments

CANDIDATES = [
    "MiniGrid-LavaCrossingS9N1-v0",
    "MiniGrid-LavaCrossingS11N5-v0",
    "MiniGrid-Empty-16x16-v0",
]


def find_goal(u):
    for x in range(u.width):
        for y in range(u.height):
            obj = u.grid.get(x, y)
            if obj is not None and obj.type == "goal":
                return (x, y)
    return None


def start_info(env, u):
    env.reset(seed=0)
    return (tuple(int(v) for v in u.agent_pos), int(u.agent_dir), find_goal(u))


for env_id in CANDIDATES:
    try:
        env = gym.make(env_id)
    except Exception as e:
        print(f"{env_id}: cannot create ({e})")
        continue
    u = env.unwrapped
    s1 = start_info(env, u)
    s2 = start_info(env, u)
    wins, rng = 0, random.Random(0)
    for _ in range(50):
        env.reset(seed=0)
        while True:
            _, r, term, trunc, _ = env.step(rng.choice([0, 1, 2]))
            if term or trunc:
                wins += int(term and r > 0)
                break
    print(f"{env_id}: grid {u.width}x{u.height}, start/dir/goal={s1}, "
          f"step limit={u.max_steps}, same on reset: {s1 == s2}, "
          f"random agent reached goal in {wins}/50 episodes")