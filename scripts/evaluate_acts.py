"""Score one agent on many acts at once (Lesson 6, section 6.1 made reusable).

Each act runs in its own process (one emulator per process), with the training
wrappers (sticky actions on) and sampled actions unless --deterministic. Prints
a table of contest scores per act and the means over the training and test acts
(section 6.4), and saves everything as JSON. Pass "random" instead of a model
to measure the random baseline.

Usage (from the repo root):
    conda run -n rl_env --no-capture-output python scripts/evaluate_acts.py experiments/runs/<name>/final_model.zip
    conda run -n rl_env --no-capture-output python scripts/evaluate_acts.py random --acts test
"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from sonic_rl.envs import TEST_ACTS, TRAIN_ACTS, resolve_acts  # noqa: E402


def play_act(job):
    """Play `episodes` episodes on one act; return the act, scores and furthest x per episode."""
    model_path, act, episodes, seed, deterministic = job
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

    from sonic_rl.envs import make_sonic_env

    torch.set_num_threads(1)
    model = None if model_path == "random" else PPO.load(model_path, device="cpu")
    rng = np.random.default_rng(seed)
    venv = VecFrameStack(DummyVecEnv([lambda: make_sonic_env(act)]), n_stack=4)
    scores, furthest, ends = [], [], []
    try:
        venv.seed(seed)
        obs = venv.reset()
        for _ in range(episodes):
            x_max = 0
            while True:
                action = (np.array([rng.integers(7)]) if model is None
                          else model.predict(obs, deterministic=deterministic)[0])
                obs, _, dones, infos = venv.step(action)
                x_max = max(x_max, infos[0]["x"])
                if dones[0]:
                    break
            info = infos[0]
            scores.append(float(info["episode"]["r"]))
            furthest.append(int(x_max))
            ends.append("time limit" if info.get("TimeLimit.truncated")
                        else "life lost" if info["lives"] < 3 else "act finished")
    finally:
        venv.close()
    return act, {"scores": scores, "furthest_x": furthest, "ended": ends}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help='path to a saved model, or "random"')
    p.add_argument("--acts", default="all", help="an act, a comma-separated list, or train/test/all")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=1000, help="different from training seeds")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--workers", type=int, default=17)
    p.add_argument("--out", type=Path, help="JSON results (default: next to the model)")
    args = p.parse_args()

    acts = resolve_acts(args.acts)
    model = args.model if args.model == "random" else str(Path(args.model).resolve())
    jobs = [(model, act, args.episodes, args.seed, args.deterministic) for act in acts]
    with mp.get_context("forkserver").Pool(min(args.workers, len(jobs))) as pool:
        results = dict(pool.map(play_act, jobs))

    print(f"\n{'act':22s} {'split':5s} {'mean':>7s} {'± se':>6s}   scores")
    for act in acts:
        s = results[act]["scores"]
        se = np.std(s, ddof=1) / np.sqrt(len(s)) if len(s) > 1 else 0.0
        split = "test" if act in TEST_ACTS else "train"
        print(f"{act:22s} {split:5s} {np.mean(s):7.0f} {se:6.0f}   {', '.join(f'{x:.0f}' for x in s)}")
    summary = {}
    for name, group in (("train", TRAIN_ACTS), ("test", TEST_ACTS), ("all", acts)):
        means = [np.mean(results[a]["scores"]) for a in group if a in results]
        if means:
            summary[name] = float(np.mean(means))
            print(f"mean over {len(means):2d} {name} acts: {summary[name]:7.0f}")
    print(f"[{'random' if model == 'random' else 'deterministic' if args.deterministic else 'sampled'} actions, "
          f"{args.episodes} episodes per act]")

    out = args.out or (Path("random_acts.json") if model == "random" else Path(model).with_name(Path(model).stem + "_acts.json"))
    out.write_text(json.dumps({"model": args.model, "episodes": args.episodes, "seed": args.seed,
                               "deterministic": args.deterministic, "summary": summary, "acts": results}, indent=1) + "\n")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
