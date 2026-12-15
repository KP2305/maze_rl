import gymnasium as gym
import numpy as np
import minigrid  # type: ignore  # registers the MiniGrid environments

MINIGRID_IDS = {
    "SimpleCrossingS9N1": "MiniGrid-SimpleCrossingS9N1-v0",
    "SimpleCrossingS11N5": "MiniGrid-SimpleCrossingS11N5-v0",
    "FourRooms": "MiniGrid-FourRooms-v0",
    "LavaCrossingS9N1": "MiniGrid-LavaCrossingS9N1-v0",
    "LavaCrossingS11N5": "MiniGrid-LavaCrossingS11N5-v0",
    "Empty16x16": "MiniGrid-Empty-16x16-v0",
}


class MiniGridTask:
    """MiniGrid maze. State = (x, y, direction). Actions: 0 left, 1 right, 2 forward.
    noise = chance that the chosen action is replaced by a random one."""
    n_actions = 3

    def __init__(self, name, layout_seed=0, max_steps=None, noise=0.0, noise_seed=0):
        self.env = gym.make(MINIGRID_IDS[name])
        self.u = self.env.unwrapped
        if max_steps is not None:
            self.u.max_steps = max_steps  # same limit for all methods
        self.max_steps = self.u.max_steps
        self.layout_seed = layout_seed
        self.noise = noise
        self.rng = np.random.default_rng(noise_seed)  # only used when noise > 0

    def _state(self):
        x, y = self.u.agent_pos
        return (int(x), int(y), int(self.u.agent_dir))

    def reset(self):
        # same seed every episode -> same maze every episode
        self.env.reset(seed=self.layout_seed)
        return self._state()

    def set_layout(self, layout_seed):
        """Switch to a different maze (used by the changing-maze experiment).
        Takes effect at the next reset()."""
        self.layout_seed = layout_seed

    def step(self, action):
        if self.noise > 0 and self.rng.random() < self.noise:
            action = int(self.rng.integers(self.n_actions))
        _, reward, terminated, truncated, _ = self.env.step(action)
        return self._state(), float(reward), bool(terminated), bool(truncated)


class FrozenLakeTask:
    """FrozenLake 8x8. State = a number 0..63. Actions: 4 moves.
    slippery=True makes the ice slippery (stochastic moves)."""
    n_actions = 4

    def __init__(self, slippery=False, noise_seed=0):
        self.env = gym.make("FrozenLake-v1", map_name="8x8", is_slippery=slippery)
        self.max_steps = self.env.spec.max_episode_steps
        self.noise_seed = noise_seed
        self._first_reset = True

    def reset(self):
        if self._first_reset:                      # seed the slipping once, so runs are repeatable
            state, _ = self.env.reset(seed=self.noise_seed)
            self._first_reset = False
        else:
            state, _ = self.env.reset()
        return int(state)

    def step(self, action):
        state, reward, terminated, truncated, _ = self.env.step(action)
        return int(state), float(reward), bool(terminated), bool(truncated)


def make_task(name, layout_seed=0, max_steps=None, noise=0.0, slippery=False, noise_seed=0):
    if name in MINIGRID_IDS:
        if slippery:
            raise ValueError("slippery only applies to FrozenLake; use noise for MiniGrid")
        return MiniGridTask(name, layout_seed, max_steps, noise, noise_seed)
    if name == "FrozenLake8x8":
        if noise > 0:
            raise ValueError("use slippery=True for FrozenLake, not noise")
        return FrozenLakeTask(slippery, noise_seed)
    raise ValueError(f"Unknown task: {name}")