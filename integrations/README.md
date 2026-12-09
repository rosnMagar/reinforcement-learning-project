# Custom stable-retro integrations

`SonicTheHedgehog-Genesis-v0/` is a copy of stable-retro 1.0.2's Sonic 1 integration,
adapted to our ROM (Sonic the Hedgehog, 1991 first release, `GM 00001009-00`,
SHA-1 `6ddb7de1e17e7f6cdb88927bd906352030daa194`). stable-retro's own copy expects a
different build (SHA-1 `69e10285…`).

What differs from the package version:

| File | Change | Why |
|---|---|---|
| `rom.sha` | Our ROM's SHA-1 | Identifies the ROM this integration is for |
| `rom.md` | Symlink to `../../roms/SonicTheHedgehog-Genesis.md` (git-ignored) | stable-retro loads the ROM from the integration folder |
| `*.state` | All 17 rebuilt from our ROM by `scripts/make_states.py` (git-ignored: run the script after setup) | The shipped states crash our ROM one frame after loading |
| `data.json` | Added `game_mode` (`0xFFF600`) and `demo` (`0xFFFFF0`) | Tells a real game apart from the attract-mode demo |

The RAM addresses for `x`, `lives`, `rings` and the rest are unchanged and work on our ROM.

## Setup on a new machine

1. Put the ROM at `roms/SonicTheHedgehog-Genesis.md` (never commit it).
2. If the symlink is missing: `ln -s ../../roms/SonicTheHedgehog-Genesis.md integrations/SonicTheHedgehog-Genesis-v0/rom.md`
3. Rebuild the save states: `conda run -n rl_env --no-capture-output python scripts/make_states.py`
4. `conda run -n rl_env --no-capture-output python scripts/check_env.py`

## Using it in code

```python
import stable_retro as retro
retro.data.add_custom_integration("/abs/path/to/integrations")
env = retro.make(
    "SonicTheHedgehog-Genesis-v0",
    state="GreenHillZone.Act1",
    scenario="contest",
    inttype=retro.data.Integrations.CUSTOM_ONLY,
    render_mode=None,
)
```

Keep the default `use_restricted_actions` (FILTERED) for agents: it removes START and MODE, so
an agent can't pause or reset the game. `make_states.py` uses `Actions.ALL` only to press START
on the title screen.
