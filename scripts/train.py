"""Train a PPO agent on Sonic (Lesson 5 of the course notes).

Settings follow section 5.6: Stable-Baselines3's Atari PPO settings with longer
rollouts. --acts picks where to play (Lesson 6): one act, a comma-separated
list, or train / test / all (section 6.4); with several acts, each game draws a
new one at every reset. --init starts from a saved agent's network instead of a
random one (fine-tuning, section 6.6). Everything goes to experiments/runs/<name>/:
    config.json        the exact settings used
    tb/                TensorBoard logs (ep_rew_mean is the contest score, section 4.5;
                       acts/<act> is the mean of that act's last 20 episodes)
    episodes.csv       every finished episode: step, act, contest score, length
    checkpoints/       a saved model every --checkpoint-every steps
    final_model.zip    the model at the end

Usage (from the repo root):
    conda run -n rl_env --no-capture-output python scripts/train.py --name ghz1_ppo_1m --steps 1000000
    conda run -n rl_env --no-capture-output python scripts/train.py --name joint_10m --acts train --steps 10000000
    conda run -n rl_env --no-capture-output python scripts/train.py --name ft_syz1 --acts SpringYardZone.Act1 \
        --init experiments/runs/joint_10m/final_model.zip
    conda run -n rl_env tensorboard --logdir experiments/runs
"""

import argparse
import csv
import json
from collections import defaultdict, deque
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback  # noqa: E402

from sonic_rl.envs import make_sonic_vec_env, resolve_acts  # noqa: E402


def linear(start: float):
    """Decay linearly from `start` to 0 over training (SB3 passes the fraction of training left)."""
    return lambda progress_remaining: progress_remaining * start


class EpisodeLog(BaseCallback):
    """Write every finished episode to a CSV and log each act's recent mean score."""

    def __init__(self, path: Path, window: int = 20):
        super().__init__()
        self.path, self.recent = path, defaultdict(lambda: deque(maxlen=window))

    def _on_training_start(self) -> None:
        self.file = open(self.path, "w", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(["step", "act", "score", "length"])

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is not None:
                self.csv.writerow([self.num_timesteps, ep["level"], round(float(ep["r"]), 2), ep["l"]])
                self.recent[ep["level"]].append(float(ep["r"]))
        return True

    def _on_rollout_end(self) -> None:
        for act, scores in self.recent.items():
            self.logger.record(f"acts/{act}", sum(scores) / len(scores))
        self.file.flush()

    def _on_training_end(self) -> None:
        self.file.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="run name; output goes to experiments/runs/<name>/")
    p.add_argument("--acts", default="GreenHillZone.Act1", help="an act, a comma-separated list, or train/test/all")
    p.add_argument("--init", type=Path, help="start from this saved model's network (fine-tuning)")
    p.add_argument("--steps", type=int, default=1_000_000, help="total agent steps (1 step = 4 frames)")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--n-steps", type=int, default=512, help="steps per game per round")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--n-epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--clip", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--checkpoint-every", type=int, default=100_000, help="agent steps between checkpoints")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    run_dir = REPO / "experiments" / "runs" / args.name
    if (run_dir / "final_model.zip").exists():
        print(f"{run_dir} already has a final model; pick another --name", file=sys.stderr)
        return 1
    acts = resolve_acts(args.acts)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args) | {"acts": acts}, indent=2, default=str) + "\n")

    venv = make_sonic_vec_env(n_envs=args.n_envs, state=acts, seed=args.seed)
    try:
        model = PPO(
            "CnnPolicy",
            venv,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            learning_rate=linear(args.lr),
            clip_range=linear(args.clip),
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            ent_coef=args.ent_coef,
            vf_coef=args.vf_coef,
            max_grad_norm=0.5,
            tensorboard_log=str(run_dir / "tb"),
            seed=args.seed,
            device=args.device,
            verbose=1,
        )
        if args.init:
            # Same architecture, so copy the weights; the optimizer and schedules start fresh.
            model.policy.load_state_dict(PPO.load(args.init, device=args.device).policy.state_dict())
            print(f"Starting from the network in {args.init}")
        checkpoints = CheckpointCallback(
            save_freq=max(args.checkpoint_every // args.n_envs, 1),  # counted in vec-env steps
            save_path=str(run_dir / "checkpoints"),
            name_prefix="ppo",
        )
        start = time.time()
        model.learn(total_timesteps=args.steps, callback=CallbackList([checkpoints, EpisodeLog(run_dir / "episodes.csv")]),
                    tb_log_name="ppo")
        elapsed = time.time() - start
        model.save(run_dir / "final_model")
    finally:
        venv.close()

    print(f"\nTrained {model.num_timesteps:,} steps in {elapsed / 60:.1f} min "
          f"({model.num_timesteps / elapsed:,.0f} steps/s). Saved {run_dir.relative_to(REPO)}/final_model.zip")
    return 0


if __name__ == "__main__":
    sys.exit(main())
