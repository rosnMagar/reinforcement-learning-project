"""Evaluate a trained Sonic agent: contest scores over N episodes, plus a video.

Plays with the same wrappers as training (sticky actions on), one game at a
time. Scores are contest points from the Monitor (out of 10,000). By default
the agent samples its actions as in training; --deterministic always takes the
most likely action instead.

Usage (from the repo root):
    conda run -n rl_env --no-capture-output python scripts/evaluate.py experiments/runs/<name>/final_model.zip
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack  # noqa: E402

from sonic_rl.envs import make_sonic_env  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("--state", default="GreenHillZone.Act1")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--video", type=Path, help="mp4 of the best episode (default: next to the model)")
    p.add_argument("--seed", type=int, default=1000, help="different from training seeds")
    args = p.parse_args()

    model = PPO.load(args.model, device="cpu")
    venv = VecFrameStack(DummyVecEnv([lambda: make_sonic_env(args.state)]), n_stack=4)
    retro_env = venv.venv.envs[0].unwrapped
    best = (-np.inf, [])
    scores = []
    try:
        venv.seed(args.seed)
        obs = venv.reset()
        for ep in range(args.episodes):
            frames, x_max, steps = [retro_env.em.get_screen()], 0, 0
            while True:
                action, _ = model.predict(obs, deterministic=args.deterministic)
                obs, _, dones, infos = venv.step(action)
                info = infos[0]
                frames.append(retro_env.em.get_screen())
                x_max, steps = max(x_max, info["x"]), steps + 1
                if dones[0]:
                    break
            score = info["episode"]["r"]
            reason = ("time limit" if info.get("TimeLimit.truncated")
                      else "life lost" if info["lives"] < 3 else "act finished")
            scores.append(score)
            print(f"  episode {ep + 1:2d}: score {score:7.1f}  furthest x {x_max:5d}  steps {steps:5d}  ended: {reason}")
            if score > best[0]:
                best = (score, frames)
    finally:
        venv.close()

    print(f"\nmean score {np.mean(scores):.1f} ± {np.std(scores, ddof=1) / np.sqrt(len(scores)) if len(scores) > 1 else 0:.1f} "
          f"(min {np.min(scores):.0f}, max {np.max(scores):.0f}) over {len(scores)} episodes "
          f"[{'deterministic' if args.deterministic else 'sampled'} actions]")
    print("baselines: random 331, runner script 3,738 (Lesson 4, section 4.8)")

    video = args.video or args.model.with_name(args.model.stem + "_best.mp4")
    h, w, _ = best[1][0].shape
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))  # 15 agent steps per second
    for frame in best[1]:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"video of the best episode (score {best[0]:.0f}): {video}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
