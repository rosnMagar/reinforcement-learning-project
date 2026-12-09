# reinforcement-learning-project

## Systems manual

This project trains a reinforcement learning agent to play Sonic the Hedgehog
on the Sega Genesis. The agent sees the game screen, chooses a controller
input, and gets feedback based on how far Sonic makes it through the act.
Training runs the game over and over so the agent can learn which inputs help
it move forward.

The project starts with one agent trained on Green Hill Act 1. A second agent
trains on 13 acts, and both agents are tested on four acts they have never
played during training. In our experiment, the second agent scored higher on
the training acts, while the first agent scored higher on the four held-out
acts. The project also checks how much it helps to start with a trained agent
when it is allowed to practice on a new act.

Start with the setup and game files below. Once the environment checks pass,
you can run a short training session or go straight to evaluation if you
already have a trained model. If you only want to see the reported results,
the last section shows how to read the saved scores from the checkout.

## Setup

### Python and the project folder

Open a terminal in the project folder. This is the folder that contains
`README.md`, `requirements.txt`, and the `scripts` directory. Run the commands
in this manual from there unless a section gives a different folder.

Use Python 3.13. The commands below assume Conda is already installed.
They create an environment named `rl_env` so the project's packages can be
installed separately from the rest of your Python setup. If you already
created it, start at `conda activate rl_env`.

```sh
conda create -n rl_env python=3.13 pip
conda activate rl_env
python --version
python -m pip install -r requirements.txt
python -m pip check
```

The version check should show Python 3.13. The last command checks the
installed packages for dependency conflicts. When you return to the project
in a new terminal, activate `rl_env` again before running the scripts.

### Packages and computer requirements

Stable Retro 1.0.2 runs the Genesis game, and Gymnasium 1.4.0 provides the
interface between the game and the agent. Stable-Baselines3 2.9.2 implements
PPO, the method used to train the agent. PyTorch 2.14.1 runs the agent's
neural network.

NumPy 2.5.4 is used for the numerical work, and OpenCV 5.0.0.93 handles
game images and evaluation video. TensorBoard 2.21.0 displays the training
plots. The versions are listed in `requirements.txt`, so the install command
above installs them together. Stable Retro has platform-specific setup
instructions if pip needs to build the emulator. [Stable Retro on PyPI](https://pypi.org/project/stable-retro/1.0.2/)

Use Bash or Zsh on Linux or macOS. Training and the multi-act evaluator
start separate Python processes to run several copies of the game. They use
Python's `forkserver` option, so on Windows run those commands from a Linux
environment such as WSL2.

A CPU can run the checks, the short training session, and evaluation. The
full training commands use eight copies of the game by default, so a
multicore machine helps. Training uses a CUDA GPU if PyTorch can see one and
uses the CPU otherwise. Pass `--device cpu` if you want to choose the CPU
yourself. The game runs without opening a window, and there are no paid
services or API keys involved.

## Game files

### Add the ROM

The game supplies the pictures and scores as the agent plays, so there is
no dataset to download. The input you need is a legally obtained ROM for
the first 1991 Genesis release of Sonic the Hedgehog, build `GM 00001009-00`.
The ROM is left out of the repository.

Create the `roms` folder, then copy your ROM into that folder and name it
`SonicTheHedgehog-Genesis.md`. Once the file is in place, run the hash
command to check which version you have.

```sh
mkdir -p roms
# Copy your ROM to roms/SonicTheHedgehog-Genesis.md before running shasum.
shasum -a 1 roms/SonicTheHedgehog-Genesis.md
```

The first part of the output should be
`6ddb7de1e17e7f6cdb88927bd906352030daa194`. If it differs, check the ROM
before moving on. Stable Retro ships with Sonic save states made for a
different build. On this ROM, those states can appear to load and then
crash when the game advances a frame.

### Build the save states

A save state places Sonic at the start of an act, ready to play. Each time
an episode begins, the project loads one of these starting points. Our
integration contains the files that tell Stable Retro what to read from the
game and how to score it. The save states are generated on your machine.

The link in the first command lets the integration find your ROM. Run it
once, then run the Python script to build and verify the states. If the
link already points to your ROM, run only the second command.

```sh
ln -s ../../roms/SonicTheHedgehog-Genesis.md \
    integrations/SonicTheHedgehog-Genesis-v0/rom.md
python scripts/make_states.py
```

The script starts the game, loads each supported act, and saves a snapshot.
It reloads each snapshot to check that Sonic starts with three lives, stays
still without input, and moves when it presses Right. It also checks that
it has started a playable level, since the title screen's demo can show
three lives too.

You should see 17 `[ OK ]` lines and `All states rebuilt and verified.`
The `.state` files go in `integrations/SonicTheHedgehog-Genesis-v0/`.
The project covers the first two Scrap Brain acts. Its third act has no
finish position in the scoring setup. The integration notes explain the
changes for this ROM. [Integration notes](integrations/README.md)

## Environment checks

Run these four scripts in order once the save states are ready.

```sh
python scripts/check_env.py
python scripts/check_wrappers.py
python scripts/check_reward.py
python scripts/check_levels.py
```

### Game and controls

The first script, `check_env.py`, opens Green Hill Act 1 and checks the
game's starting values, including Sonic's lives and rings. It waits with
no input and then holds Right. Sonic should stay in place during the
first part and move right at a plausible speed during the second. Open
`experiments/check_env/start.png` and `experiments/check_env/after_right.png`
if you want to see the two points in the game.

The second script, `check_wrappers.py`, checks what the agent sees and how its
inputs reach the game. The agent gets small grayscale pictures and chooses
from seven button combinations. A choice normally lasts four game frames.
Sometimes the previous button carries over for the first frame. That delay
is called a sticky action, and it makes a fixed sequence of inputs less
reliable.

The script also checks the time limit and the four-picture stack the agent
uses to see motion. It saves a strip of those four pictures, oldest first,
to `experiments/check_wrappers/stack.png`.

### Scores and level selection

The third script, `check_reward.py`, checks how the project records progress.
When Sonic backs up and reaches the same spot again, he gets no extra
training reward for covering that ground twice. The script also checks
that the score reported for evaluation still follows the contest rules.
At the end, it prints scores for random play and for a simple runner that
moves and jumps using a pattern.

The last script, `check_levels.py`, checks that the game loads the correct
act when a new episode starts. It checks that the training sampler leaves
the four test acts out, that scores start fresh when the game switches
acts, and that the finished episode is labeled with the act it played.

Each script should finish with `All checks passed.` If you see `[FAIL]`,
read the line for the check that failed. If the game cannot load or moves
incorrectly in the first check, verify the ROM hash and link, then rebuild
the save states before trying to train.

## Short training and evaluation

The short run is a way to see the whole process on a CPU. It starts two
copies of Green Hill Act 1, trains for 8,192 decisions across both copies,
and saves a model. The second command loads that model and plays two
episodes. This small run checks that the training and evaluation scripts
work together. The agent has only had a little practice by that point.

```sh
python scripts/train.py --name smoke --steps 8192 --n-envs 2 --device cpu
python scripts/evaluate.py experiments/runs/smoke/final_model.zip \
    --episodes 2 --seed 1000 --deterministic
```

As training runs, PPO prints progress tables in the terminal. The final
line gives the number of steps, elapsed time, and the path to the saved model.
The evaluator prints the score, farthest position reached, steps played, and
how each episode ended. It reports the mean and standard error after the
two episodes.

The evaluator also saves `final_model_best.mp4` beside the model. Open it to
see what Sonic did in the highest-scoring episode. If you run the short
training again, choose a different `--name` and use the same new name in
the evaluation path. The training script stops if a run with that name
already has a final model.

## Main experiments

### Train on Green Hill Act 1

The first full run gives the agent one million steps in Green Hill Act 1.
A step is one decision by the agent, usually spanning four frames of the
game. The number in `--steps` is the total across all copies of the game.

```sh
python scripts/train.py --name ghz1_ppo_1m --acts GreenHillZone.Act1 \
    --steps 1000000 --seed 0
```

When training finishes, run the evaluator on the same act. It plays ten
episodes and saves a video of the best one. Green Hill Act 1 is the default
act, so the command also works without `--state`.

```sh
python scripts/evaluate.py experiments/runs/ghz1_ppo_1m/final_model.zip \
    --state GreenHillZone.Act1 --episodes 10 --seed 1000
```

Our original run took 9.3 minutes. The average score near the end of
training was about 4,578. In the separate ten-episode evaluation, the
agent averaged 4,424 points with a standard error of 200. It still got
caught at the spikes or stuck in the loops, which you can look for in a
new evaluation video.

### Train on 13 acts

The joint run starts with a new agent and draws one of the 13 training
acts each time an episode starts. It trains for ten million steps and
saves a checkpoint every million steps. A checkpoint is a copy of the
agent saved partway through training, so it can be evaluated later.

```sh
python scripts/train.py --name joint_10m --acts train \
    --steps 10000000 --checkpoint-every 1000000 --seed 0
```

The four held-out acts are Green Hill Act 2, Spring Yard Act 1, Star Light
Act 3, and Scrap Brain Act 1. The training code uses the names
`GreenHillZone.Act2`, `SpringYardZone.Act1`, `StarLightZone.Act3`, and
`ScrapBrainZone.Act1`. These names also work when you want to run an
evaluation on an individual act.

### Compare the agents

Once both training runs finish, use the multi-act evaluator to score
random play and the two saved agents on the same 17 acts. Each command
plays five episodes per act. The four workers let the evaluator run
several acts at a time. Use `--workers 1` if the machine struggles with
several copies of the game.

```sh
python scripts/evaluate_acts.py random --acts all --episodes 5 \
    --seed 1000 --workers 4 --out experiments/random_acts.json

python scripts/evaluate_acts.py experiments/runs/ghz1_ppo_1m/final_model.zip \
    --acts all --episodes 5 --seed 1000 --workers 4

python scripts/evaluate_acts.py experiments/runs/joint_10m/final_model.zip \
    --acts all --episodes 5 --seed 1000 --workers 4
```

The terminal shows a row for each act with its average, standard error, and
individual scores. The summary averages the act means, giving each act
equal weight within its group. For a saved model, the detailed results go
in `final_model_acts.json` next to the model. The file includes episode
scores, furthest positions, ending reasons, and the group averages.

In our comparison, random play averaged 666 points on the training acts
and 457 on the held-out acts. The Green Hill agent averaged 1,991 and
1,999 points on those groups. The joint agent averaged 2,422 and 921.
Practicing on the 13 acts helped the joint agent on those acts, while
its average on the four new acts fell below the Green Hill agent's.

### Check performance during training

After joint training, run the same evaluation on the saved checkpoints.
The loop reads the model ZIPs in the checkpoint folder and writes a
results file next to each one.

```sh
for model in experiments/runs/joint_10m/checkpoints/ppo_*_steps.zip; do
    python scripts/evaluate_acts.py "$model" --acts all --episodes 5 \
        --seed 1000 --workers 4
done
```

Use the step count in each filename to put the scores in training order.
In our saved sweep, the held-out average reached about 1,741 at two
million steps and dropped to about 914 at the ten-million-step
checkpoint. The training-act average held up over the same period.

We found the two-million-step peak by looking at the held-out scores
after training. To choose a checkpoint for a fresh test, you would need
another set of acts for making that choice.

### Practice on the held-out acts

This experiment starts after the held-out comparison. Now the agent can
practice on each of those acts. For each act, train one agent from scratch
and train another one starting with the joint model. Both get a million
steps on that act. The `--init` option copies what the joint agent learned
and starts a new training schedule.

```sh
joint=experiments/runs/joint_10m/final_model.zip
for act in GreenHillZone.Act2 SpringYardZone.Act1 StarLightZone.Act3 ScrapBrainZone.Act1; do
    python scripts/train.py --name "scratch_$act" --acts "$act" \
        --steps 1000000 --seed 0
    python scripts/train.py --name "ft_$act" --acts "$act" \
        --steps 1000000 --seed 0 --init "$joint"

    python scripts/evaluate.py "experiments/runs/scratch_$act/final_model.zip" \
        --state "$act" --episodes 10 --seed 1000
    python scripts/evaluate.py "experiments/runs/ft_$act/final_model.zip" \
        --state "$act" --episodes 10 --seed 1000
done
```

Compare the two averages for each act, then average the four act scores
for each approach. In our experiment, starting from the joint agent
helped on three of the four acts. The average rose from 2,281 to 2,829.
Star Light Act 3 was the exception, where the agent trained from scratch
scored higher. These scores measure how well the agents played after
practicing on the acts.

## Training files and plots

Each run saves its files under `experiments/runs/<name>/`. Open
`config.json` to see the settings used for the run, including the chosen
acts. Open `episodes.csv` to see where each finished episode was played,
how long it lasted, and what it scored. The step column shows when it
ended during the training run.

During training, model copies go in `checkpoints/`. At the end, the
script writes `final_model.zip`, which is the file the evaluation
commands load. Training collects a batch of decisions at a time. It
finishes the last batch before saving, so the actual number of steps
may be a little higher than the amount requested.

### Open TensorBoard

Run the command below from the project folder with `rl_env` active.
Open `http://localhost:6006` in your browser and select the run you want
to see. TensorBoard reads the logs in each run's `tb/` folder.

```sh
tensorboard --logdir experiments/runs
```

In the Scalars tab, `rollout/ep_rew_mean` shows how the recent average
contest score changes during training. The entries under `acts/` show
each act's average over up to its last 20 finished episodes. The act
plots help when a run plays a mix of levels.

### Read the scores

An episode ends when Sonic loses a life, reaches the end of the act, or
hits the limit of 4,500 agent steps. The contest score gives up to 9,000
points for progress and up to 1,000 more for a fast finish. The episode
CSV, TensorBoard score plots, and evaluation scripts all report contest
points.

During training, PPO receives a smaller reward based on reaching new
ground. If Sonic heads backward and returns to his previous position,
he has to move farther before getting more of that reward. This is
why the environment checks print the training reward and contest score
separately.

The evaluation commands use seed 1000 for the game environment. By
default, the trained agent still samples its actions, so the same model
can get different scores across runs. Use `--deterministic` to have it
pick its most likely action each time. The game's sticky actions still
apply. The reported numbers give you a reference for the shape of the
results and can vary with a new training run.

## Reviewing the project without full training

The joint run takes substantially longer than the short CPU run, and the
fine-tuning comparison adds eight more training runs. How long they take
depends on your CPU, the number of games running at once, and whether
PyTorch can use a GPU.

### With a saved model

If you have the correct ROM and an original model ZIP from the project
author, build the save states and run evaluation directly. Create the
run folder shown in the commands above and put the ZIP there as
`final_model.zip`, or pass the path where you saved it. You can use a
checkpoint ZIP in the same way. The evaluators load the model on the CPU.

For example, with the joint model in the run folder, you can watch it
play Star Light Act 3. The single-act evaluator prints the scores and
saves the best episode. Here the video gets a name that identifies the
act, so it can sit beside other evaluation videos from the same model.

```sh
python scripts/evaluate.py experiments/runs/joint_10m/final_model.zip \
    --state StarLightZone.Act3 --episodes 5 --seed 1000 \
    --video experiments/runs/joint_10m/starlight-act3.mp4
```

### With the ROM only

Run the environment checks and the short CPU training example. For a
comparison that needs no trained model, you can measure random play
across the acts. This only needs the Python setup, ROM, and save states.

```sh
mkdir -p experiments
python scripts/evaluate_acts.py random --acts all --episodes 5 \
    --seed 1000 --workers 4 --out experiments/random_acts.json
```

The same command works with `--acts test` if you only want results on
the four held-out acts. Choose a different `--out` filename if you want
to keep both sets of scores.

### With the checkout only

The presentation includes the saved Green Hill training curve and joint
checkpoint scores. The curve is a list of step and rolling-score pairs.
Each checkpoint row gives the step, the training and test means, and
the four individual test-act means. You can read those files with
standard Python, even if you have not set up the emulator.

```sh
python - <<'PY'
import json
from pathlib import Path

assets = Path("presentation/assets")
curve = json.loads((assets / "curve_1m.json").read_text())
checkpoints = json.loads((assets / "ckpt.json").read_text())
step, score = curve[-1]
print(f"Green Hill training curve ends at {step:,} steps with a score of {score:.1f}")
print("      steps     train      test")
for step, train, test, _ in checkpoints:
    print(f"{step:11,} {train:9.1f} {test:9.1f}")
PY
```

The table should show ten checkpoints and the highest test score should
be on the two-million-step row. The saved files are the
[Green Hill training curve](presentation/assets/curve_1m.json) and the
[joint checkpoint scores](presentation/assets/ckpt.json).

To see those scores as plots, follow the presentation setup to render
the slides with Manim. The slides can use the saved data from this
checkout. Missing game screenshots and clips appear as labeled panels
unless you supply the course-notes assets. [Presentation setup](presentation/README.md)
