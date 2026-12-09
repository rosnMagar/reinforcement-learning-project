# The talk

A 10-minute talk on the project, built with [Manim](https://www.manim.community/) and
[manim-slides](https://github.com/jeertmans/manim-slides). The speaker notes are in `sonic_talk.py`.

## Install

System tools (Manim needs all of them):

| Tool | Debian/Ubuntu | macOS (Homebrew) | Windows |
|---|---|---|---|
| ffmpeg | `sudo apt install ffmpeg` | `brew install ffmpeg` | `winget install ffmpeg` |
| LaTeX with `dvisvgm` (for the equations) | `sudo apt install texlive texlive-latex-extra dvisvgm` | `brew install --cask mactex-no-gui` | [MiKTeX](https://miktex.org/) |
| Cairo and Pango (only if pip has to build them) | `sudo apt install libcairo2-dev libpango1.0-dev pkg-config` | `brew install cairo pango pkg-config` | not needed (wheels) |
| Lato font | `sudo apt install fonts-lato` | `brew install --cask font-lato` | [Google Fonts](https://fonts.google.com/specimen/Lato) |

Python packages, from the repo root:

    pip install -r presentation/requirements.txt

Tested with Python 3.12 and 3.13. `manim-slides present` (the full-screen player) also needs a
Qt binding, which is large, so it isn't in the requirements: `pip install pyside6`. Rendering and
the HTML export work without it.

## Assets

The game screenshots and demo clips in `presentation/assets/` are not in git, because they
are frames of a copyrighted game. Without them the talk still renders: each missing picture or
clip shows as a labelled grey panel. The training curve and checkpoint scores (`*.json`)
are in git.

To build the real assets from the course-notes folder (needs ffmpeg and the Lato font):

    python presentation/make_assets.py <course-notes folder>

## Render and present

From `presentation/`:

    manim-slides render --resolution 1920,1080 --frame_rate 30 sonic_talk.py SonicTalk
    manim-slides present SonicTalk                  # full screen: space / arrow keys
    manim-slides convert SonicTalk sonic_talk.html  # web page with speaker notes (press S)

For a quick draft, render with `-ql` (480p) instead of `--resolution ... --frame_rate ...`.
