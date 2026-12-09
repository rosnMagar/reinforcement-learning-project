"""Check the Lesson 4 reward wrappers, then measure baselines on the new reward.

Each check has one right answer (Lesson 4, sections 4.6 and 4.7), on Green Hill Act 1:
  1. telescoping: over an episode, the contest total is 9000 x final progress and the
     new-ground total is 9000 x furthest progress,
  2. the ruler: Monitor's episode score equals the raw contest total, not the shaped one,
  3. backtracking: run right, left, right; contest goes negative on the way back,
     new-ground stays at 0 until Sonic passes his old furthest point,
  4. scale: every reward PPO sees is exactly 0.01 x the new-ground reward,
then baselines (random agent and a runner script) in both units.

Usage (from the repo root):
    conda run -n rl_env --no-capture-output python scripts/check_reward.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from sonic_rl.envs import REWARD_SCALE, make_sonic_env  # noqa: E402

LEFT, RIGHT, JUMP = 0, 1, 6
GHZ1_END_X = 0x2560  # level_max_x for zone 0, act 0 in the integration's script.lua


def report(name: str, ok: bool, detail: str) -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def runner(t: int, rng=None) -> int:
    """The scripted runner from section 4.1: 16 steps of RIGHT, then 8 of B (jump)."""
    return JUMP if (t // 8) % 3 == 2 else RIGHT


def progress_reward(x: int, x0: int) -> float:
    """What the contest reward should total if Sonic is at x (script.lua: calc_progress)."""
    end = GHZ1_END_X - x0
    return 9000 * min(max(x - x0, 0), end) / end


def play(env, actions, seed=0):
    """Play a fixed action list; return start x, per-step rewards, x after each step, last info."""
    env.reset(seed=seed)
    x0 = env.unwrapped.data.lookup_value("x")
    rewards, xs, info = [], [], {}
    for a in actions:
        _, r, terminated, truncated, info = env.step(a)
        rewards.append(r)
        xs.append(info["x"])
        if terminated or truncated:
            break
    return x0, np.array(rewards), np.array(xs), info


def check_telescoping_and_ruler(steps: int = 600) -> bool:
    env = make_sonic_env(max_episode_steps=steps, reward_scale=None)  # Monitor + NewGround, unscaled
    try:
        x0, rewards, xs, info = play(env, [runner(t) for t in range(steps)])
    finally:
        env.close()
    final, furthest = progress_reward(xs[-1], x0), progress_reward(xs.max(), x0)
    shaped = rewards.sum()
    ok = report(
        "1. telescoping",
        abs(shaped - furthest) < 1e-3,  # rewards are summed in float32 inside the emulator
        f"{len(rewards)} steps, x {x0} -> {xs[-1]} (furthest {xs.max()}): new-ground total {shaped:.4f}, "
        f"9000 x furthest progress {furthest:.4f}",
    )
    monitored = info.get("episode", {}).get("r")
    ok &= report(
        "2. the ruler",
        monitored is not None and abs(monitored - final) < 1e-3 and abs(monitored - shaped) > 1,
        f"Monitor score {monitored}, 9000 x final progress {final:.4f}, shaped total {shaped:.1f}",
    )
    return ok


def check_backtracking() -> bool:
    actions = [RIGHT] * 40 + [LEFT] * 30 + [RIGHT] * 50
    legs = [(0, 40), (40, 70), (70, 120)]
    runs = {}
    for name, kwargs in (("contest", dict(new_ground=False)), ("new ground", dict(new_ground=True))):
        env = make_sonic_env(sticky_prob=0.0, monitor=False, reward_scale=None, **kwargs)
        try:
            runs[name] = play(env, actions)
        finally:
            env.close()
    x0, contest, xs, _ = runs["contest"]
    _, new, xs2, _ = runs["new ground"]
    # Both runs must follow the identical path (sticky actions off) and reach the last leg.
    same_path = np.array_equal(xs, xs2) and len(xs) > legs[2][0]

    # Pressing LEFT while running right brakes first, so Sonic skids a little
    # further right before turning: that skid is real new ground. So test the
    # exact rule step by step: pay iff x passes the furthest point so far.
    best = np.maximum.accumulate(np.concatenate([[x0], xs]))
    expected = np.array([progress_reward(best[i + 1], x0) - progress_reward(best[i], x0) for i in range(len(xs))])
    behind = xs <= best[:-1]  # steps that end at or behind the old furthest point
    back = slice(*legs[1])
    ok = (
        same_path
        and contest[back].sum() < 0
        and np.all(new >= 0)
        and np.allclose(new, expected, rtol=0, atol=1e-2)
        and np.all(new[behind] == 0)
        and behind[legs[2][0]:].any()
        and abs(new.sum() - progress_reward(xs.max(), x0)) < 1e-3
    )
    still_behind = np.nonzero(behind)[0]
    sums = lambda r: ", ".join(f"{r[slice(*leg)].sum():+.1f}" for leg in legs)  # noqa: E731
    return report(
        "3. backtracking",
        ok,
        f"x {x0} -> {xs[legs[0][1] - 1]} -> {xs[legs[1][1] - 1]} -> {xs[-1]}; "
        f"per leg contest [{sums(contest)}], new ground [{sums(new)}]; "
        f"{len(still_behind)} steps behind the old furthest point paid 0"
        + (f"; Sonic died at step {len(xs)}" if len(xs) < len(actions) else ""),
    )


def check_scale(steps: int = 200) -> bool:
    actions = [runner(t) for t in range(steps)]
    out = {}
    for scale in (None, REWARD_SCALE):
        env = make_sonic_env(sticky_prob=0.0, monitor=False, reward_scale=scale)
        try:
            out[scale] = play(env, actions)[1]
        finally:
            env.close()
    unscaled, scaled = out[None], out[REWARD_SCALE]
    return report(
        "4. scale",
        len(scaled) == len(unscaled) and np.allclose(scaled, REWARD_SCALE * unscaled, rtol=0, atol=1e-12)
        and unscaled.sum() > 0,
        f"{len(scaled)} steps: totals {unscaled.sum():.2f} unscaled vs {scaled.sum():.4f} scaled "
        f"(x {REWARD_SCALE}); largest step {scaled.max():.3f}",
    )


def baselines(episodes: int, seed: int) -> None:
    print(f"\nBaselines on Green Hill Act 1 with the full training stack, {episodes} episodes each "
          f"(score = contest points from Monitor; train = what PPO receives)")
    for name in ("random", "runner"):
        env = make_sonic_env()
        try:
            rng = np.random.default_rng(seed)
            scores, trains = [], []
            for ep in range(episodes):
                env.reset(seed=seed + ep)
                total, t = 0.0, 0
                while True:
                    a = rng.integers(7) if name == "random" else runner(t)
                    _, r, terminated, truncated, info = env.step(a)
                    total += r
                    t += 1
                    if terminated or truncated:
                        break
                scores.append(info["episode"]["r"])
                trains.append(total)
            print(f"  {name:6s}: score {np.mean(scores):7.1f} ± {np.std(scores, ddof=1) / np.sqrt(episodes):5.1f}"
                  f"  train {np.mean(trains):6.2f}   scores: {', '.join(f'{s:.0f}' for s in scores)}")
        finally:
            env.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ok = check_telescoping_and_ruler()
    ok &= check_backtracking()
    ok &= check_scale()
    baselines(args.episodes, args.seed)
    print("\nAll checks passed." if ok else "\nSome checks FAILED; see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
