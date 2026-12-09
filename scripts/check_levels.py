"""Check the Lesson 6 act sampler (section 6.7, checks 1 and 2).

  1. sampler: over many resets every training act comes up about equally often,
     no test act ever does, and the RAM's zone/act numbers match the act chosen,
  2. switching acts: when one game moves from act to act, the contest reward of
     each episode still adds up to 9000 x that act's own progress, so nothing
     (start x, act length, previous progress) leaks from the act before,
  3. labels: the Monitor's episode record (info["episode"]["level"]) names the act.

Usage (from the repo root):
    conda run -n rl_env --no-capture-output python scripts/check_levels.py
"""

import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from sonic_rl.envs import ALL_ACTS, INTEGRATIONS, SONIC1, TEST_ACTS, TRAIN_ACTS, LevelSampler, make_sonic_env  # noqa: E402

RIGHT, JUMP = 1, 6
# Zone numbers as stored in RAM (same table as scripts/make_states.py); acts count from 0.
ZONE_IDS = {"GreenHillZone": 0, "LabyrinthZone": 1, "MarbleZone": 2, "StarLightZone": 3, "SpringYardZone": 4, "ScrapBrainZone": 5}


def report(name: str, ok: bool, detail: str) -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def ram_ids(act: str) -> tuple[int, int]:
    zone, n = act.split(".Act")
    return ZONE_IDS[zone], int(n) - 1


def level_max_x() -> dict[tuple[int, int], int]:
    """The end-of-act x positions from the integration's script.lua."""
    lua = (INTEGRATIONS / SONIC1 / "script.lua").read_text()
    return {(int(z), int(a)): int(x, 16) for z, a, x in re.findall(r'\["zone=(\d),act=(\d)"\]\s*=\s*0x([0-9A-Fa-f]+)', lua)}


def sampler_of(env) -> LevelSampler:
    while not isinstance(env, LevelSampler):
        env = env.env
    return env


def check_sampler(resets: int = 1300) -> bool:
    env = make_sonic_env(TRAIN_ACTS, monitor=False, new_ground=False, reward_scale=None)
    wrong = []
    try:
        env.reset(seed=0)
        for _ in range(resets - 1):
            _, info = env.reset()
            ram = (env.unwrapped.data.lookup_value("zone"), env.unwrapped.data.lookup_value("act"))
            if ram != ram_ids(info["level"]):
                wrong.append((info["level"], ram))
        counts = sampler_of(env).counts
    finally:
        env.close()
    n = np.array([counts[a] for a in TRAIN_ACTS])
    expected = resets / len(TRAIN_ACTS)
    chi2 = float(((n - expected) ** 2 / expected).sum())  # 12 degrees of freedom: 99.9% of draws below 32.9
    ok = sum(counts.values()) == resets and chi2 < 32.9 and not wrong and not set(counts) & set(TEST_ACTS)
    return report(
        "1. sampler",
        ok,
        f"{resets} resets over {len(TRAIN_ACTS)} acts: counts {n.min()}–{n.max()} (expected {expected:.0f}), "
        f"chi-square {chi2:.1f} (fail above 32.9); test acts drawn: {len(set(counts) & set(TEST_ACTS))}; "
        f"RAM zone/act mismatches: {len(wrong)}",
    )


def check_switching(order=("GreenHillZone.Act1", "MarbleZone.Act1", "GreenHillZone.Act1", "LabyrinthZone.Act2",
                           "StarLightZone.Act1", "SpringYardZone.Act3", "MarbleZone.Act3"), steps: int = 300) -> bool:
    """Play the runner in a fixed sequence of acts within one game; compare each episode's reward total."""
    ends = level_max_x()
    env = make_sonic_env(list(order), sticky_prob=0.0, monitor=False, new_ground=False, reward_scale=None,
                         max_episode_steps=steps)
    sampler = sampler_of(env)
    ok, lines = True, []
    try:
        for i, act in enumerate(order):
            sampler.acts = [act]  # force the next act
            _, info = env.reset(seed=0) if i == 0 else env.reset()
            x0 = env.unwrapped.data.lookup_value("x")
            total, first, t = 0.0, None, 0
            while True:
                _, r, terminated, truncated, info = env.step(JUMP if (t // 8) % 3 == 2 else RIGHT)
                total += r
                first = r if first is None else first
                t += 1
                if terminated or truncated:
                    break
            end = ends[ram_ids(act)] - x0
            want = 9000 * min(max(info["x"] - x0, 0), end) / end
            good = info["level"] == act and abs(total - want) < 1e-2 and abs(first) < 50
            ok &= good
            lines.append(f"{act}: start x {x0}, end x {info['x']}, total {total:.1f} vs {want:.1f}, first step {first:+.1f}"
                         + ("" if good else "  <-- WRONG"))
    finally:
        env.close()
    report("2. switching acts", ok, f"{len(order)} episodes in one game, acts in a fixed order")
    for line in lines:
        print("     " + line)
    return ok


def check_labels(episodes: int = 6) -> bool:
    env = make_sonic_env(ALL_ACTS, max_episode_steps=40)
    seen = []
    try:
        env.reset(seed=1)
        for _ in range(episodes):
            played = sampler_of(env).act
            while True:
                _, _, terminated, truncated, info = env.step(RIGHT)
                if terminated or truncated:
                    break
            seen.append((played, info["episode"].get("level")))
            env.reset()
    finally:
        env.close()
    return report("3. labels", all(a == b for a, b in seen),
                  ", ".join(f"{a} -> episode['level']={b}" for a, b in seen[:3]) + f" ... ({len(seen)} episodes)")


def main() -> int:
    ok = check_sampler()
    ok &= check_switching()
    ok &= check_labels()
    print("\nAll checks passed." if ok else "\nSome checks FAILED; see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
