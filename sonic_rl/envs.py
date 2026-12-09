"""Sonic environments with the preprocessing from Lessons 3 and 4.

The stack, from the inside out (see sections 3.6 and 4.5 of the course notes):

    RetroEnv          1 step = 1 frame, obs (224, 320, 3), action MultiBinary(12)
    LevelSampler      picks the act for each episode; info["level"] names it (Lesson 6)
    Discretizer       action -> Discrete(7)
    StickyFrameSkip   1 step = 4 frames, rewards summed, sticky actions (p = 0.25)
    WarpFrame         obs -> (84, 84, 1) gray, area-averaged
    TimeLimit         4500 steps (= 18,000 frames = 5 minutes) -> truncated=True
    Monitor           records each episode's contest score (the number we report)
    NewGround         pays only for new furthest progress, never negative
    RewardScale       x 0.01, so PPO's value loss stays in a sane range

Frame stacking happens later, at the vectorized level (`make_sonic_vec_env`).

stable-retro allows only one emulator per process, so parallel games must run in
separate processes (SubprocVecEnv), and a script must close one env before
making the next.
"""

from collections.abc import Sequence
from pathlib import Path

import gymnasium as gym
import numpy as np
import stable_retro as retro
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.atari_wrappers import WarpFrame
from stable_baselines3.common.monitor import Monitor

REPO = Path(__file__).resolve().parent.parent
INTEGRATIONS = REPO / "integrations"
SONIC1 = "SonicTheHedgehog-Genesis-v0"

# The 7 actions from OpenAI's Retro Contest baselines (Lesson 3, section 3.5).
SONIC_ACTIONS = [
    ["LEFT"],
    ["RIGHT"],
    ["LEFT", "DOWN"],
    ["RIGHT", "DOWN"],
    ["DOWN"],
    ["DOWN", "B"],
    ["B"],
]

FRAME_SKIP = 4
STICKY_PROB = 0.25
MAX_EPISODE_STEPS = 4500  # agent steps; x FRAME_SKIP = 18,000 frames, the contest's frame_limit
REWARD_SCALE = 0.01  # as in OpenAI's Sonic baselines (Lesson 4, section 4.2)

# Lesson 6, section 6.4: the four Sonic 1 acts the 2018 Retro Contest held out
# as its test set. We never train on them or choose settings by them.
ALL_ACTS = [
    f"{zone}.Act{act}"
    for zone, n_acts in [
        ("GreenHillZone", 3), ("MarbleZone", 3), ("SpringYardZone", 3),
        ("LabyrinthZone", 3), ("StarLightZone", 3), ("ScrapBrainZone", 2),
    ]
    for act in range(1, n_acts + 1)
]
TEST_ACTS = ["GreenHillZone.Act2", "SpringYardZone.Act1", "StarLightZone.Act3", "ScrapBrainZone.Act1"]
TRAIN_ACTS = [a for a in ALL_ACTS if a not in TEST_ACTS]


def resolve_acts(spec: str) -> list[str]:
    """'train', 'test', 'all', or a comma-separated list of act names."""
    named = {"train": TRAIN_ACTS, "test": TEST_ACTS, "all": ALL_ACTS}
    acts = list(named[spec]) if spec in named else [a.strip() for a in spec.split(",") if a.strip()]
    unknown = [a for a in acts if a not in ALL_ACTS]
    if unknown or not acts:
        raise ValueError(f"unknown acts {unknown}; choose from {ALL_ACTS} or train/test/all")
    return acts


class LevelSampler(gym.Wrapper):
    """Start every episode in an act drawn uniformly from `acts` (Lesson 6, section 6.5).

    Loads the act's save state just before the emulator resets. The contest
    reward's Lua script is re-run on every reset, so it measures progress
    against the new act's start and length. Adds info["level"] (e.g.
    "MarbleZone.Act2") to every step so the Monitor can record which act each
    episode was played in. (info["act"] is already taken: it is the RAM act number.)
    """

    def __init__(self, env: gym.Env, acts: Sequence[str]):
        super().__init__(env)
        self.acts = list(acts)
        self.act = self.acts[0]
        self._rng = np.random.default_rng()
        self.counts = dict.fromkeys(self.acts, 0)  # episodes started per act (for checks)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.act = self.acts[self._rng.integers(len(self.acts))]
        self.counts[self.act] += 1
        self.env.unwrapped.load_state(self.act, retro.data.Integrations.CUSTOM_ONLY)
        obs, info = self.env.reset(seed=seed, options=options)
        info["level"] = self.act
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["level"] = self.act
        return obs, reward, terminated, truncated, info


class Discretizer(gym.ActionWrapper):
    """Let the agent choose one of a few button combinations by number."""

    def __init__(self, env: gym.Env, combos: list[list[str]]):
        super().__init__(env)
        assert isinstance(env.action_space, gym.spaces.MultiBinary)
        buttons = env.unwrapped.buttons
        unknown = {b for combo in combos for b in combo} - set(buttons)
        if unknown:
            raise ValueError(f"unknown buttons {sorted(unknown)}; this console has {buttons}")
        self.combos = combos
        self._table = [np.isin(buttons, combo).astype(np.int8) for combo in combos]
        self.action_space = gym.spaces.Discrete(len(combos))

    def action(self, act):
        return self._table[int(act)].copy()


class StickyFrameSkip(gym.Wrapper):
    """Hold each action for `n` frames and sum the rewards.

    With probability `stickprob`, the first frame of a step still uses the
    previous action (a one-frame delay), so a memorized button sequence can't
    replay exactly. Stops early if the episode ends partway through a step.
    """

    def __init__(self, env: gym.Env, n: int = FRAME_SKIP, stickprob: float = STICKY_PROB):
        super().__init__(env)
        self.n = n
        self.stickprob = stickprob
        self._rng = np.random.default_rng()
        self._prev = None
        self.stuck_steps = 0  # how many steps started with a sticky frame (for checks)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._prev = None
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        total = 0.0
        stuck = self._prev is not None and self._rng.random() < self.stickprob
        self.stuck_steps += stuck
        for i in range(self.n):
            act = self._prev if (i == 0 and stuck) else action
            obs, reward, terminated, truncated, info = self.env.step(act)
            total += reward
            if terminated or truncated:
                break
        self._prev = action
        return obs, total, terminated, truncated, info


class NewGround(gym.Wrapper):
    """Reward only new furthest progress (Lesson 4, section 4.3).

    The contest reward is a change in progress, so its running sum is the
    current progress. This wrapper pays the increase in that sum's maximum, so
    backing up costs nothing and is paid nothing until Sonic passes his old
    furthest point. The episode total telescopes to the furthest progress.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._progress = 0.0
        self._best = 0.0

    def reset(self, **kwargs):
        self._progress = self._best = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._progress += reward
        new = max(0.0, self._progress - self._best)
        self._best = max(self._best, self._progress)
        return obs, new, terminated, truncated, info


class RewardScale(gym.RewardWrapper):
    """Multiply every reward by a constant (Lesson 4, section 4.2)."""

    def __init__(self, env: gym.Env, scale: float = REWARD_SCALE):
        super().__init__(env)
        self.scale = scale

    def reward(self, reward):
        return reward * self.scale


def make_sonic_env(
    state: str | Sequence[str] = "GreenHillZone.Act1",
    *,
    game: str = SONIC1,
    scenario: str = "contest",
    frame_skip: int = FRAME_SKIP,
    sticky_prob: float = STICKY_PROB,
    max_episode_steps: int | None = MAX_EPISODE_STEPS,
    size: int = 84,
    monitor: bool = True,
    new_ground: bool = True,
    reward_scale: float | None = REWARD_SCALE,
) -> gym.Env:
    """One preprocessed Sonic game (no frame stack; see `make_sonic_vec_env`).

    With `monitor=False, new_ground=False, reward_scale=None` you get the
    Lesson 3 stack alone, with the raw contest reward. `state` may be one act
    or a list of acts to draw from at every reset.
    """
    acts = [state] if isinstance(state, str) else list(state)
    retro.data.add_custom_integration(str(INTEGRATIONS))
    env = retro.make(
        game,
        state=acts[0],
        scenario=scenario,
        inttype=retro.data.Integrations.CUSTOM_ONLY,
        render_mode=None,
    )
    env = LevelSampler(env, acts)
    env = Discretizer(env, SONIC_ACTIONS)
    env = StickyFrameSkip(env, n=frame_skip, stickprob=sticky_prob)
    env = WarpFrame(env, width=size, height=size)
    if max_episode_steps is not None:
        env = TimeLimit(env, max_episode_steps=max_episode_steps)
    if monitor:
        # Inside the shaping wrappers, so it records contest points (section 4.5).
        env = Monitor(env, info_keywords=("level",))  # info["episode"]["level"] says where it was played
    if new_ground:
        env = NewGround(env)
    if reward_scale is not None:
        env = RewardScale(env, reward_scale)
    return env


def make_sonic_vec_env(n_envs: int = 8, state: str | Sequence[str] = "GreenHillZone.Act1", n_stack: int = 4, seed: int = 0, **kwargs):
    """`n_envs` games in separate processes, each observation a stack of `n_stack` frames.

    Observation shape: (n_envs, 84, 84, n_stack).
    """
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack

    def factory():
        def _init():
            return make_sonic_env(state, **kwargs)

        return _init

    venv = SubprocVecEnv([factory() for _ in range(n_envs)], start_method="forkserver")
    venv.seed(seed)  # game i gets seed + i at its first reset
    return VecFrameStack(venv, n_stack=n_stack)
