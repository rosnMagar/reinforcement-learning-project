"""Rebuild the Sonic 1 save states from *our* ROM.

The .state files shipped with stable-retro were recorded on a different build of
Sonic 1 (SHA-1 69e10285...). A save state is a snapshot of the whole console,
including the CPU's place in the game's code, so on our ROM (SHA-1 6ddb7de1...)
those states crash one frame after loading. This script boots our ROM from
power-on, starts a game, steers the level loader to each act by writing the
zone/act bytes in RAM during the fade from the title screen, waits for the
level to finish loading, and saves a fresh state.

Each new state is then reloaded and checked: a real game (not the attract
demo), correct zone/act, 3 lives, Sonic standing still with no input, and
Sonic moving right at a plausible speed while RIGHT is held.

Usage (from the repo root):
    conda run -n rl_env --no-capture-output python scripts/make_states.py
"""

import gzip
import sys
from pathlib import Path

import numpy as np
import stable_retro as retro

REPO = Path(__file__).resolve().parent.parent
GAME = "SonicTheHedgehog-Genesis-v0"
GAME_DIR = REPO / "integrations" / GAME

# Zone numbers as the game stores them in RAM (see script.lua in the integration).
ZONES = {
    "GreenHillZone": (0, 3),
    "LabyrinthZone": (1, 3),
    "MarbleZone": (2, 3),
    "StarLightZone": (3, 3),
    "SpringYardZone": (4, 3),
    "ScrapBrainZone": (5, 2),  # Act 3 is a Labyrinth-style level with no end marker
}

MAX_DX_PER_FRAME = 24  # Sonic's speed is capped at 16 px/frame; leave some slack

# Values of the game_mode byte (0xFFF600), added to data.json.
MODE_TITLE, MODE_DEMO, MODE_LEVEL = 0x04, 0x08, 0x0C


def in_real_game(info: dict) -> bool:
    """True in a player-controlled level, False on menus or in the attract demo.

    The demo also shows lives == 3, so lives alone can't tell them apart.
    """
    return info["game_mode"] == MODE_LEVEL and info["demo"] == 0


def make_env(state, actions=retro.Actions.FILTERED):
    retro.data.add_custom_integration(str(REPO / "integrations"))
    return retro.make(
        GAME,
        state=state,
        scenario="contest",
        inttype=retro.data.Integrations.CUSTOM_ONLY,
        use_restricted_actions=actions,
        render_mode=None,
    )


def boot_to(zone: int, act: int) -> bytes:
    """Power on, start a game in the given zone/act, return the emulator state."""
    # The default FILTERED action set has no START button (so agents can't
    # pause), but we need START to leave the title screen.
    env = make_env(retro.State.NONE, actions=retro.Actions.ALL)
    try:
        env.reset()
        noop = np.zeros(len(env.buttons), dtype=np.int8)
        start = noop.copy()
        start[env.buttons.index("START")] = 1

        # Wait for the title screen. If the attract-mode demo starts first,
        # press START to leave it (the demo ignores the controller otherwise).
        info = env.step(noop)[4]
        for f in range(3000):
            if info["game_mode"] == MODE_TITLE:
                break
            press_start = info["game_mode"] == MODE_DEMO and f % 20 == 0
            info = env.step(start if press_start else noop)[4]
        else:
            raise RuntimeError("never reached the title screen")
        # Tap START on the title screen until the game mode changes (the title
        # ignores input until its intro animation ends). After each tap, keep
        # overriding zone/act through the fade, because the title screen resets
        # them to Green Hill Act 1 before the level loads.
        since_tap = None
        for f in range(1500):
            on_title = info["game_mode"] == MODE_TITLE
            tap = on_title and f % 40 < 3
            if tap and f % 40 == 0:
                since_tap = 0
            if since_tap is not None and since_tap < 150:
                env.data.set_value("zone", zone)
                env.data.set_value("act", act)
            info = env.step(start if tap else noop)[4]
            if since_tap is not None:
                since_tap += 1
                if info["game_mode"] == MODE_LEVEL and since_tap >= 150:
                    break
        if not in_real_game(info):
            raise RuntimeError(f"not in a real game (game_mode={info['game_mode']:#x}, demo={info['demo']})")

        # Wait until the level has loaded: x is set and has stopped changing.
        stable, last = 0, None
        for _ in range(600):
            info = env.step(noop)[4]
            stable = stable + 1 if info["x"] > 0 and info["x"] == last else 0
            last = info["x"]
            if stable >= 10:
                break
        else:
            raise RuntimeError("the level never finished loading")
        if not in_real_game(info):
            raise RuntimeError("left the real game while the level loaded")
        return env.em.get_state()
    finally:
        env.close()


def verify(path: Path, zone: int, act: int) -> str:
    """Reload a state and prove the player controls Sonic.

    First give no input for 180 frames: Sonic must stay put (in the attract
    demo he would run on his own). Then hold RIGHT for 300 frames: he must move
    right at a plausible speed. Running blindly into an enemy can kill him;
    that is real gameplay, so a death during this phase is allowed.
    """
    env = make_env(str(path))
    try:
        env.reset()
        noop = np.zeros(len(env.buttons), dtype=np.int8)
        right = noop.copy()
        right[env.buttons.index("RIGHT")] = 1
        problems = []

        info = {}
        idle_xs = []
        for _ in range(180):
            info = env.step(noop)[4]
            idle_xs.append(info["x"])
        if max(idle_xs) - min(idle_xs) > 2:
            problems.append(f"Sonic moved {max(idle_xs) - min(idle_xs)} px with no input (demo?)")
        if info["lives"] != 3:
            problems.append(f"starts with lives={info['lives']}")

        xs, died = [], False
        for _ in range(300):
            _, _, terminated, truncated, info = env.step(right)
            if terminated or truncated:
                died = info["lives"] < 3
                break
            xs.append(info["x"])
        if not in_real_game(info):
            problems.append(f"not a real game (game_mode={info['game_mode']:#x}, demo={info['demo']})")
        if (info["zone"], info["act"]) != (zone, act):
            problems.append(f"zone/act is {info['zone']}/{info['act']}")
        max_step = int(np.abs(np.diff(xs)).max()) if len(xs) > 1 else 0
        if max_step > MAX_DX_PER_FRAME:
            problems.append(f"x jumped {max_step} px in one frame")
        if xs[-1] <= xs[0]:
            problems.append("Sonic did not move right")
        if problems:
            raise RuntimeError("; ".join(problems))
        note = " (then died: blind running hits enemies and pits)" if died else ""
        return f"x {xs[0]} -> {xs[-1]} in {len(xs)} frames, max {max_step} px/frame{note}"
    finally:
        env.close()


def main() -> int:
    failures = 0
    for name, (zone, n_acts) in ZONES.items():
        for act in range(n_acts):
            path = GAME_DIR / f"{name}.Act{act + 1}.state"
            try:
                path.write_bytes(gzip.compress(boot_to(zone, act)))
                print(f"[ OK ] {path.name:28s} {verify(path, zone, act)}")
            except RuntimeError as err:
                failures += 1
                print(f"[FAIL] {path.name:28s} {err}")
    print(f"\n{failures} failure(s)." if failures else "\nAll states rebuilt and verified.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
