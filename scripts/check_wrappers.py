"""Check the Lesson 3 preprocessing wrappers, then rerun the random baseline.

Each check is chosen so that it fails if its layer is wrong (Lesson 3, section 3.7):
  1. shapes and types: (84, 84, 1) uint8 observations, Discrete(7) actions,
  2. each of the 7 actions presses exactly the buttons in the table,
  3. frame skip: one wrapped step equals 4 raw frames, rewards summed
     (sticky actions off; the emulator is deterministic, so they must match exactly),
  4. sticky actions happen about 25% of the time,
  5. the time limit ends an idle episode at step 4500 with truncated=True, terminated=False,
  6. stacking: 2 parallel games give (2, 84, 84, 4); at reset the stack is 3 black frames
     and the real one, and
     shows motion after running; PNGs saved for a visual check,
then a random agent choosing uniformly among the 7 actions.

stable-retro allows one emulator per process, so each check closes its env before the next.

Usage (from the repo root):
    conda run -n rl_env --no-capture-output python scripts/check_wrappers.py
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from sonic_rl.envs import (  # noqa: E402
    MAX_EPISODE_STEPS,
    SONIC_ACTIONS,
    Discretizer,
    StickyFrameSkip,
    make_sonic_env,
    make_sonic_vec_env,
)

OUT_DIR = REPO / "experiments" / "check_wrappers"
# Test the Lesson 3 layers on their own, with the raw contest reward (no Lesson 4 shaping).
LESSON3 = dict(monitor=False, new_ground=False, reward_scale=None)
RIGHT, DOWN, JUMP = 1, 4, 6


def report(name: str, ok: bool, detail: str) -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def find(env, cls):
    while not isinstance(env, cls):
        env = env.env
    return env


def check_spaces() -> bool:
    env = make_sonic_env(**LESSON3)
    try:
        obs, _ = env.reset(seed=0)
        ok = report(
            "1. spaces",
            obs.shape == (84, 84, 1) and obs.dtype == np.uint8
            and env.observation_space.shape == (84, 84, 1) and env.action_space.n == 7,
            f"obs {obs.shape} {obs.dtype}, observation_space {env.observation_space.shape}, action_space {env.action_space}",
        )
        disc = find(env, Discretizer)
        buttons = env.unwrapped.buttons
        wrong = []
        for a, combo in enumerate(SONIC_ACTIONS):
            pressed = [b for b, bit in zip(buttons, disc.action(a)) if bit]
            if sorted(pressed) != sorted(combo):
                wrong.append(f"{a}: {pressed} != {combo}")
        table = ", ".join(f"{a}={'+'.join(c)}" for a, c in enumerate(SONIC_ACTIONS))
        ok &= report("2. action table", not wrong, "; ".join(wrong) or table)
        return ok
    finally:
        env.close()


def scripted_actions(n_steps: int) -> list[int]:
    # Run right, with a jump every so often, so x and the reward both change.
    return [JUMP if (t // 6) % 4 == 3 else RIGHT for t in range(n_steps)]


def check_frame_skip(n_steps: int = 60) -> bool:
    actions = scripted_actions(n_steps)

    env = make_sonic_env(**LESSON3, frame_skip=4, sticky_prob=0.0, max_episode_steps=None)
    try:
        env.reset(seed=0)
        wrapped = [env.step(a) for a in actions]
    finally:
        env.close()

    env = make_sonic_env(**LESSON3, frame_skip=1, sticky_prob=0.0, max_episode_steps=None)
    try:
        env.reset(seed=0)
        raw = [env.step(a) for a in actions for _ in range(4)]
    finally:
        env.close()

    raw_rewards = np.array([r[1] for r in raw]).reshape(n_steps, 4).sum(axis=1)
    wrapped_rewards = np.array([w[1] for w in wrapped])
    xs_wrapped = [w[4]["x"] for w in wrapped]
    xs_raw = [raw[4 * t + 3][4]["x"] for t in range(n_steps)]
    obs_equal = all(np.array_equal(w[0], raw[4 * t + 3][0]) for t, w in enumerate(wrapped))
    same = np.allclose(wrapped_rewards, raw_rewards) and xs_wrapped == xs_raw and obs_equal
    return report(
        "3. frame skip",
        same and xs_wrapped[-1] > xs_wrapped[0] and wrapped_rewards.sum() > 0,
        f"{n_steps} steps vs {4 * n_steps} raw frames: rewards, x and observations identical={same}; "
        f"x {xs_wrapped[0]} -> {xs_wrapped[-1]}, reward {wrapped_rewards.sum():.1f}",
    )


def check_sticky(n_steps: int = 3000, seed: int = 0) -> bool:
    env = make_sonic_env(**LESSON3, max_episode_steps=None)
    try:
        sticky = find(env, StickyFrameSkip)
        rng = np.random.default_rng(seed)
        env.reset(seed=seed)
        eligible = 0  # every step except the first after a reset can stick
        first = True
        for _ in range(n_steps):
            _, _, terminated, truncated, _ = env.step(rng.integers(7))
            eligible += not first
            first = False
            if terminated or truncated:
                env.reset()
                first = True
        rate = sticky.stuck_steps / eligible
        sd = np.sqrt(0.25 * 0.75 / eligible)
        return report(
            "4. sticky actions",
            abs(rate - 0.25) < 4 * sd,
            f"{sticky.stuck_steps} of {eligible} steps stuck = {rate:.3f} (expected 0.250 ± {sd:.3f})",
        )
    finally:
        env.close()


def check_time_limit() -> bool:
    env = make_sonic_env(**LESSON3)
    try:
        env.reset(seed=0)
        t0 = time.perf_counter()
        early = None
        for step in range(1, MAX_EPISODE_STEPS + 1):
            _, _, terminated, truncated, info = env.step(DOWN)  # crouch: Sonic stays put
            if (terminated or truncated) and step < MAX_EPISODE_STEPS:
                early = step
                break
        fps = 4 * step / (time.perf_counter() - t0)
        return report(
            "5. time limit",
            early is None and truncated and not terminated and info["lives"] == 3,
            f"ended at step {step} ({4 * step} frames): truncated={truncated}, terminated={terminated}, "
            f"lives={info['lives']}" + (f" (ENDED EARLY at {early})" if early else "")
            + f"; emulator ran at {fps:,.0f} frames/s",
        )
    finally:
        env.close()


def check_stack() -> bool:
    venv = make_sonic_vec_env(n_envs=2, seed=0, **LESSON3)
    try:
        obs = venv.reset()
        # SB3 fills the stack with black (zero) frames at reset and puts the first
        # real frame last, so the agent can tell an episode start from standing still.
        at_reset = (obs.shape == (2, 84, 84, 4) and obs.dtype == np.uint8
                    and not obs[:, :, :, :3].any() and obs[:, :, :, 3].any())
        for a in scripted_actions(40):
            obs, _, _, _ = venv.step(np.array([a, a]))
        frames = [obs[0, :, :, k] for k in range(4)]
        moving = all(not np.array_equal(frames[k], frames[k + 1]) for k in range(3))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / "stack.png"
        big = [cv2.resize(f, (168, 168), interpolation=cv2.INTER_NEAREST) for f in frames]
        cv2.imwrite(str(path), np.hstack(big))
        return report(
            "6. frame stack",
            at_reset and moving,
            f"obs {obs.shape} {obs.dtype}; at reset 3 black frames + 1 real={at_reset}; "
            f"frames differ after running={moving}; saved {path.relative_to(REPO)} (oldest left)",
        )
    finally:
        venv.close()


def random_baseline(episodes: int, max_steps: int, seed: int) -> None:
    env = make_sonic_env(**LESSON3, max_episode_steps=max_steps)
    try:
        rng = np.random.default_rng(seed)
        returns = []
        print(f"\nRandom agent over the 7 actions: {episodes} episodes, at most {max_steps} steps "
              f"({4 * max_steps} frames) each")
        for ep in range(episodes):
            _, info = env.reset(seed=seed + ep)
            total, x_start, x_max, steps = 0.0, None, 0, 0
            while True:
                _, reward, terminated, truncated, info = env.step(rng.integers(7))
                total += reward
                steps += 1
                x_start = info["x"] if x_start is None else x_start
                x_max = max(x_max, info["x"])
                if terminated or truncated:
                    break
            reason = "time limit" if truncated else ("life lost" if info["lives"] < 3 else "act finished")
            returns.append(total)
            print(f"  episode {ep + 1}: return {total:8.1f}  furthest right {x_max - x_start:5d} px  "
                  f"steps {steps:5d}  ended: {reason}")
        print(f"  mean return {np.mean(returns):.1f} (Lesson 2 random baseline over 126 actions: 247.8)")
    finally:
        env.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=1125, help="1125 steps = 4500 frames, as in Lesson 2")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ok = check_spaces()
    ok &= check_frame_skip()
    ok &= check_sticky(seed=args.seed)
    ok &= check_time_limit()
    ok &= check_stack()
    random_baseline(args.episodes, args.max_steps, args.seed)
    print("\nAll checks passed." if ok else "\nSome checks FAILED; see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
