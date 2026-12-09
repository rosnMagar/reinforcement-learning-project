"""Verify the custom Sonic integration and measure a random-agent baseline.

Runs the checks from Lesson 2 (section 2.5) of the course notes:
  1. the save state loads with our ROM,
  2. the HUD values read from RAM look right, and it's a real game, not the
     attract-mode demo (which also shows 3 lives but ignores the controller),
  3. with no input Sonic stands still,
  4. holding RIGHT moves Sonic right at a possible speed and earns reward,
  5. screenshots are saved for a visual check,
then plays a few episodes with random button presses as a baseline.

Usage (from the repo root):
    conda run -n rl_env --no-capture-output python scripts/check_env.py
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import stable_retro as retro

REPO = Path(__file__).resolve().parent.parent
GAME = "SonicTheHedgehog-Genesis-v0"
OUT_DIR = REPO / "experiments" / "check_env"
MAX_DX_PER_FRAME = 24  # Sonic's speed is capped at 16 px/frame; leave some slack
MODE_LEVEL = 0x0C  # game_mode value while a level is being played


def in_real_game(info: dict) -> bool:
    return info["game_mode"] == MODE_LEVEL and info["demo"] == 0


def make_env(state: str, scenario: str):
    # Search only our integrations/ folder, so a broken setup fails loudly
    # instead of silently falling back to the package's own files.
    retro.data.add_custom_integration(str(REPO / "integrations"))
    return retro.make(
        GAME,
        state=state,
        scenario=scenario,
        inttype=retro.data.Integrations.CUSTOM_ONLY,
        render_mode=None,
    )


def save_frame(obs: np.ndarray, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    cv2.imwrite(str(path), cv2.cvtColor(obs, cv2.COLOR_RGB2BGR))
    return path


def report(name: str, ok: bool, detail: str) -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def run_checks(env, hold_steps: int) -> bool:
    obs, _ = env.reset(seed=0)
    ok = report("1. load state", obs.shape == (224, 320, 3), f"observation shape {obs.shape}")
    start_png = save_frame(obs, "start.png")

    noop = np.zeros(env.action_space.shape, dtype=np.int8)
    obs, _, _, _, info = env.step(noop)
    hud_ok = (info["zone"], info["act"], info["lives"], info["rings"]) == (0, 0, 3, 0)
    ok &= report(
        "2. HUD from RAM",
        hud_ok and in_real_game(info),
        f"zone={info['zone']} act={info['act']} lives={info['lives']} rings={info['rings']} "
        f"x={info['x']} y={info['y']} game_mode={info['game_mode']:#x} demo={info['demo']}",
    )

    idle = [info["x"]]
    for _ in range(180):
        obs, _, _, _, info = env.step(noop)
        idle.append(info["x"])
    drift = max(idle) - min(idle)
    ok &= report("3. no input", drift <= 2, f"180 frames idle: Sonic moved {drift} px")

    right = noop.copy()
    right[env.buttons.index("RIGHT")] = 1
    xs, total, done = [info["x"]], 0.0, False
    for _ in range(hold_steps):
        obs, reward, terminated, truncated, info = env.step(right)
        total += reward
        xs.append(info["x"])
        if terminated or truncated:
            done = True
            break
    dx = xs[-1] - xs[0]
    # A crashed game can still "pass" a dx > 0 test (garbage RAM), so also demand
    # a physically possible speed and HUD values that still make sense.
    max_step = int(np.abs(np.diff(xs)).max())
    sane = max_step <= MAX_DX_PER_FRAME and info["lives"] == 3 and (info["zone"], info["act"]) == (0, 0)
    ok &= report(
        "4. hold RIGHT",
        dx > 0 and total > 0 and sane,
        f"{len(xs) - 1} frames: x {xs[0]} -> {xs[-1]} (dx={dx}, max {max_step} px/frame), "
        f"reward {total:.1f}, lives={info['lives']} zone/act={info['zone']}/{info['act']}"
        + (" (episode ended early)" if done else ""),
    )
    after_png = save_frame(obs, "after_right.png")
    report("5. screenshots", True, f"saved {start_png.relative_to(REPO)} and {after_png.relative_to(REPO)}; check them by eye")
    return ok


def random_baseline(env, episodes: int, max_frames: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = env.action_space.shape[0]
    returns, max_xs = [], []
    print(f"\nRandom agent: {episodes} episodes, at most {max_frames} frames each")
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        total, x_start, x_max, reason = 0.0, None, None, "frame cap"
        for frame in range(max_frames):
            action = rng.integers(0, 2, size=n, dtype=np.int8)
            _, reward, terminated, truncated, info = env.step(action)
            total += reward
            x_start = info["x"] if x_start is None else x_start
            x_max = info["x"] if x_max is None else max(x_max, info["x"])
            if not in_real_game(info):
                reason = f"LEFT THE GAME (game_mode={info['game_mode']:#x}, demo={info['demo']})"
                break
            if terminated or truncated:
                reason = "life lost or act finished"
                break
        returns.append(total)
        max_xs.append(x_max - x_start)
        print(f"  episode {ep + 1}: return {total:8.1f}  furthest right {x_max - x_start:5d} px  "
              f"frames {frame + 1:5d}  ended: {reason}")
    print(f"  mean return {np.mean(returns):.1f} (contest scale: 10,000 = perfect run)")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", default="GreenHillZone.Act1")
    p.add_argument("--scenario", default="contest", help="scenario, xpos or contest")
    p.add_argument("--hold-steps", type=int, default=200)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max-frames", type=int, default=4500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    env = make_env(args.state, args.scenario)
    try:
        print(f"{GAME} / {args.state} / scenario={args.scenario}")
        print(f"buttons: {env.buttons}\n")
        ok = run_checks(env, args.hold_steps)
        random_baseline(env, args.episodes, args.max_frames, args.seed)
    finally:
        env.close()
    print("\nAll checks passed." if ok else "\nSome checks FAILED; see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
