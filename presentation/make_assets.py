"""Collect the pictures, data and demo clips the talk uses into presentation/assets/.

Sources: the course-notes working folder (pictures, training curves, agent videos)
and experiments/runs/ (checkpoint scores). Demo clips are cut from the best-of-10
evaluation videos, upscaled with nearest-neighbour to keep the pixels sharp, and
framed at 1920x1080 in the deck's colours so they sit between Manim slides.

Usage (from the repo root):
    python presentation/make_assets.py <course-notes folder>
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
BG = "0x0F1420"
FONT = "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/lato/Lato-Regular.ttf"

IMAGES = {
    "l3/img/full.png": "full.png",
    "l3/img/gray84.png": "gray84.png",
    "l3/img/stack0.png": "stack0.png",
    "l3/img/stack1.png": "stack1.png",
    "l3/img/stack2.png": "stack2.png",
    "l3/img/stack3.png": "stack3.png",
    "l6/img/zones.png": "zones.png",
    "l5/img/spikes.png": "spikes.png",
    "l5/img/loop.png": "loop.png",
    "l6/img/joint_slz3.png": "joint_slz3.png",
}

# (source video, start s, duration s, title, caption)
DEMOS = {
    "demo_ghz1.mp4": ("l6/vid/ghz1.raw.mp4", 0, 24, "Demo 1: Green Hill 1, after 1M steps (9 minutes of training)",
                      "Trained on this act only. Best of 10 episodes, score 5,143; first 24 seconds, real time."),
    "demo_slz3.mp4": ("l6/vid/joint_slz3.raw.mp4", 0, 4.6, "Demo 2: the joint agent on Star Light 3, an unseen act",
                      "Trained 10M steps on 13 other acts. It jumps into the first enemy, in all 10 episodes (score 412)."),
    "demo_syz1.mp4": ("l6/vid/ft_syz1.raw.mp4", 0, 30, "Demo 3: fine-tuned on Spring Yard 1 for 1M steps",
                      "Starts from the joint agent. Best of 10, score 6,730: three quarters of the act."),
}


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "’").replace(",", "\\,")


def main() -> int:
    notes = Path(sys.argv[1])
    ASSETS.mkdir(exist_ok=True)
    for src, dst in IMAGES.items():
        shutil.copy(notes / src, ASSETS / dst)

    tb = json.loads((notes / "tb_1m.json").read_text())
    (ASSETS / "curve_1m.json").write_text(json.dumps(tb["rollout/ep_rew_mean"]))
    shutil.copy(notes / "l6/ckpt.json", ASSETS / "ckpt.json")

    for out, (src, start, dur, title, caption) in DEMOS.items():
        vf = (f"scale=1200:840:flags=neighbor,pad=1920:1080:360:130:color={BG},"
              f"drawtext=fontfile={FONT}:text='{esc(title)}':x=360:y=50:fontsize=44:fontcolor=0xEEF1F6,"
              f"drawtext=fontfile={FONT_REG}:text='{esc(caption)}':x=360:y=1000:fontsize=30:fontcolor=0x8A93A6,"
              "fps=30,format=yuv420p")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(dur), "-i", str(notes / src),
                        "-vf", vf, "-an", "-c:v", "libx264", "-crf", "20", "-movflags", "+faststart",
                        str(ASSETS / out)], check=True)
        print("made", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
