"""A 10-minute talk on the project, as Manim slides.

Build the assets first (presentation/make_assets.py), then from presentation/:
    manim-slides render --resolution 1920,1080 --frame_rate 30 sonic_talk.py SonicTalk
    manim-slides present SonicTalk                 # full-screen player (space / arrow keys)
    manim-slides convert SonicTalk sonic_talk.html  # web page with speaker notes (press S)

Each `next_slide(notes=...)` starts a slide; the notes are what to say (~10 min in all).
"""

import json
from pathlib import Path

import numpy as np
from manim import (DL, AnimationGroup, DOWN, LEFT, ORIGIN, RIGHT, UL, UP, UR, Arrow, Axes, Create, CurvedArrow, DashedLine,
                   DecimalNumber, Dot, FadeIn, FadeOut, GrowFromEdge, Group, ImageMobject, Indicate,
                   LaggedStart, Line, MathTex, MoveAlongPath, Rectangle, RoundedRectangle, Text, Transform,
                   ValueTracker, VGroup, VMobject, Write, always_redraw, config, linear, smooth)
from manim import RESAMPLING_ALGORITHMS  # nearest-neighbour for pixel art
from manim_slides import Slide

A = Path(__file__).resolve().parent / "assets"

BG, PANEL = "#0F1420", "#1A2233"
INK, MUTED = "#EEF1F6", "#8A93A6"
COBALT, GOLD, TEAL, RED = "#5B8DEF", "#F2B544", "#3CC6B0", "#F0645A"
FONT = "Lato"

config.background_color = BG


def T(s, size=30, color=INK, weight="NORMAL"):
    return Text(s, font=FONT, font_size=size, color=color, weight=weight)


def M(s, size=40, color=INK):
    return MathTex(s, font_size=size, color=color)


def placeholder(label, width, height):
    """Stands in for a game screenshot or clip missing from assets/ (they are not in git)."""
    r = Rectangle(width=width, height=height, stroke_color=MUTED, stroke_width=2,
                  fill_color=PANEL, fill_opacity=1)
    t = T(label, 22, MUTED)
    if t.width > width * 0.85:
        t.scale_to_fit_width(width * 0.85)
    return Group(r, t.move_to(r))


def picture(name, height):
    if not (A / name).exists():
        # the real files' shapes: 84x84 frames are square, zones.png is a 960x448 mosaic
        aspect = 1 if name.startswith(("gray84", "stack")) else 960 / 448 if name == "zones.png" else 320 / 224
        return placeholder(name, height * aspect, height)
    im = ImageMobject(str(A / name))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.height = height
    return im


def box(label, w, h, color, sub=None, size=28):
    r = RoundedRectangle(corner_radius=0.14, width=w, height=h, stroke_color=color, stroke_width=3,
                         fill_color=color, fill_opacity=0.14)
    t = T(label, size, INK, "BOLD")
    if sub:
        s = T(sub, size - 8, MUTED)
        VGroup(t, s).arrange(DOWN, buff=0.12).move_to(r)
        return VGroup(r, t, s)
    t.move_to(r)
    return VGroup(r, t)


def heading(num, text):
    n = T(num, 26, GOLD, "BOLD")
    h = T(text, 44, INK, "BOLD")
    g = VGroup(n, h).arrange(RIGHT, buff=0.3, aligned_edge=DOWN)
    return g.to_corner(UL, buff=0.6)


def bullets(lines, size=28, color=INK, buff=0.28):
    rows = VGroup(*[VGroup(Dot(radius=0.06, color=GOLD), T(s, size, color)).arrange(RIGHT, buff=0.22)
                    for s in lines])
    return rows.arrange(DOWN, aligned_edge=LEFT, buff=buff)


def fmt(n):
    return f"{n:,.0f}"


class SonicTalk(Slide):
    def clear(self, run_time=0.6):
        if self.mobjects:
            self.play(FadeOut(Group(*self.mobjects)), run_time=run_time)
        self.clear_updaters_all()

    def clear_updaters_all(self):
        for m in self.mobjects:
            m.clear_updaters()
        self.remove(*self.mobjects)

    def section(self, notes):
        """Start a new slide, fading out the previous one as its first animation."""
        self.next_slide(notes=notes)
        self.clear()

    def demo(self, name, notes, loop=False):
        if self.mobjects:  # a short fade slide that runs straight on into the clip
            self.next_slide(auto_next=True)
            self.clear()
        if (A / name).exists():
            self.next_slide(src=A / name, loop=loop, notes=notes)
            return
        self.next_slide(notes=notes)
        self.clear()
        msg = T(f"Demo clip {name} is not in presentation/assets/", 30, MUTED)
        hint = T("Rebuild it with presentation/make_assets.py (see presentation/README.md)", 24, MUTED)
        self.play(FadeIn(Group(placeholder("", 12.4, 6.7), VGroup(msg, hint).arrange(DOWN, buff=0.3))))

    def construct(self):
        self.title_slide()
        self.roadmap()
        self.rl_loop()
        self.environment()
        self.preprocessing()
        self.reward()
        self.ppo()
        self.network()
        self.training()
        self.demo("demo_ghz1.mp4", "Real time, sampled actions. Watch it clear the ledge, ride the logs and the "
                  "loops. Later in this episode it rolls back and forth in the loops until the 5-minute limit.")
        self.generalization()
        self.overfitting()
        self.demo("demo_slz3.mp4", "Star Light 3 is a test act. The joint agent jumps into this spiked enemy "
                  "three seconds in, every single time. Earlier checkpoints got past it: this habit appeared "
                  "around 5M steps. That's what overfitting looks like on screen.", loop=True)
        self.finetuning()
        self.demo("demo_syz1.mp4", "Spring Yard 1, a test act, after 1M steps of fine-tuning from the joint "
                  "agent. Best run on any new act: about three quarters of the way through.")
        self.closing()

    # 1 ---------------------------------------------------------------
    def title_slide(self):
        self.next_slide(notes="Hi. This project trains an agent to play Sonic the Hedgehog from pixels, "
                        "with no knowledge of the game except the screen and a progress signal. "
                        "I'll go through the whole pipeline, show the agent playing, and then the "
                        "interesting part: what happens on levels it has never seen.")
        frame = picture("full.png", 3.9).to_edge(RIGHT, buff=0.6).shift(DOWN * 0.2)
        eyebrow = T("REINFORCEMENT LEARNING\nON THE SEGA GENESIS", 22, GOLD, "BOLD")
        title = T("Teaching an agent\nto play Sonic", 60, INK, "BOLD")
        sub = T("PPO  ·  stable-retro  ·  17 acts of Sonic 1", 28, MUTED)
        g = VGroup(eyebrow, title, sub).arrange(DOWN, aligned_edge=LEFT, buff=0.4).to_edge(LEFT, buff=0.7)
        self.play(FadeIn(frame, shift=LEFT * 0.4), Write(title), run_time=1.6)
        self.play(FadeIn(eyebrow), FadeIn(sub, shift=UP * 0.2))

    # 2 ---------------------------------------------------------------
    def roadmap(self):
        self.section(notes="Six steps. First make the game an RL environment, then shrink what the agent "
                        "sees, define the reward, pick the algorithm, PPO, train it, and finally test whether "
                        "it generalizes. Every step had at least one surprise.")
        h = heading("", "The pipeline")
        names = [("Environment", "ROM to Gym API"), ("Preprocessing", "84×84, 4 frames"),
                 ("Reward", "progress"), ("PPO", "the learner"), ("Training", "1M steps"),
                 ("Generalization", "17 acts")]
        colors = [GOLD, GOLD, GOLD, COBALT, COBALT, TEAL]
        boxes = VGroup(*[box(n, 2.6, 1.3, c, s, 26) for (n, s), c in zip(names, colors)])
        top_row = VGroup(*boxes[:3]).arrange(RIGHT, buff=1.0)
        bottom_row = VGroup(*boxes[3:][::-1]).arrange(RIGHT, buff=1.0)  # snake: PPO sits under Reward
        VGroup(top_row, bottom_row).arrange(DOWN, buff=1.0).shift(DOWN * 0.3)
        arrows = VGroup(*[Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), buff=0.1, color=MUTED,
                                stroke_width=3) for i in (0, 1)],
                        *[Arrow(boxes[i].get_left(), boxes[i + 1].get_right(), buff=0.1, color=MUTED,
                                stroke_width=3) for i in (3, 4)])
        down = Arrow(boxes[2].get_bottom(), boxes[3].get_top(), buff=0.1, color=MUTED, stroke_width=3)
        self.play(FadeIn(h))
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in boxes], lag_ratio=0.25), run_time=2)
        self.play(Create(arrows), Create(down))

    # 3 ---------------------------------------------------------------
    def rl_loop(self):
        self.section(notes="The setting is the standard RL loop. The agent sees a state, picks an action, "
                        "the game returns a reward and the next state. Nobody tells it which action was "
                        "right; it has to find out from reward alone, often much later.")
        h = heading("1", "The reinforcement learning loop")
        agent = box("Agent", 3.2, 1.6, COBALT, "policy π(a | s)")
        env = box("Sonic", 3.2, 1.6, GOLD, "Genesis emulator")
        VGroup(agent, env).arrange(RIGHT, buff=4.2).shift(UP * 0.5)
        top = Arrow(agent.get_corner(UR) + LEFT * 0.4, env.get_corner(UL) + RIGHT * 0.4, buff=0.1,
                    color=INK, stroke_width=4, path_arc=-0.6)
        bot = Arrow(env.get_corner(DL) + RIGHT * 0.4, agent.get_corner(DL) + RIGHT * 0.6 + DOWN * 0.0, buff=0.1,
                    color=INK, stroke_width=4, path_arc=-0.6)
        lt = T("action  aₜ  (7 button combos)", 26).next_to(top, UP, buff=0.15)
        lb = T("state  sₜ₊₁  (screen)     reward  rₜ", 26).next_to(bot, DOWN, buff=0.15)
        self.play(FadeIn(h), FadeIn(agent), FadeIn(env))
        self.play(Create(top), FadeIn(lt))
        self.play(Create(bot), FadeIn(lb))
        dot = Dot(color=GOLD, radius=0.12)
        path = VMobject().set_points_as_corners([*top.get_all_points(), *bot.get_all_points()])
        self.play(MoveAlongPath(dot, path), run_time=2.5, rate_func=linear)
        self.play(FadeOut(dot))

        self.next_slide(notes="The goal is the expected discounted return. Gamma 0.99 means rewards about a "
                        "hundred steps ahead, around six seconds of play, still count.")
        ret = M(r"G_t = r_t + \gamma\, r_{t+1} + \gamma^2 r_{t+2} + \dots", 46)
        obj = M(r"\max_\theta\; J(\theta) = \mathbb{E}_{\pi_\theta}\!\left[G_0\right], \qquad \gamma = 0.99", 40,
                MUTED)
        VGroup(ret, obj).arrange(DOWN, buff=0.35).to_edge(DOWN, buff=0.7)
        self.play(Write(ret))
        self.play(FadeIn(obj, shift=UP * 0.2))

    # 4 ---------------------------------------------------------------
    def environment(self):
        self.section(notes="stable-retro turns a ROM into a Gym environment. The emulator runs the "
                        "cartridge, a JSON file names RAM addresses, like Sonic's x position, and a scenario "
                        "file turns those into reward and done. Our cartridge was a different revision from "
                        "the one stable-retro expects: its save states crashed the game, so I built our own "
                        "integration and regenerated all 17 starting states.")
        h = heading("2", "Turning a cartridge into an environment")
        layers = [("ROM", "512 KB cartridge image", MUTED), ("Emulator", "Genesis CPU, 60 frames / s", MUTED),
                  ("RAM variables", "x at 0xFFD008, lives, rings, zone, act", GOLD),
                  ("Scenario", "reward and episode end", GOLD),
                  ("Gymnasium API", "reset() → s,  step(a) → s, r, done", COBALT)]
        stack = VGroup(*[box(n, 6.4, 0.95, c, s, 26) for n, s, c in layers])
        stack.arrange(UP, buff=0.18).to_edge(LEFT, buff=0.9).shift(DOWN * 0.45)
        self.play(FadeIn(h))
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.3) for b in stack], lag_ratio=0.35), run_time=2.5)
        self.next_slide(notes="The surprise: the ROM checksum didn't match.")
        warn = VGroup(T("Surprise", 24, RED, "BOLD"),
                      T("Our ROM revision didn't match\nstable-retro's. Its save states\ncrashed the game.", 26),
                      T("Fix: our own integration,\nall 17 start states rebuilt.", 26, TEAL)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        panel = RoundedRectangle(corner_radius=0.15, width=warn.width + 0.7, height=warn.height + 0.7,
                                 stroke_color=RED, stroke_width=2, fill_color=PANEL, fill_opacity=1)
        card = VGroup(panel, warn.move_to(panel)).to_edge(RIGHT, buff=0.8).shift(DOWN * 0.45)
        self.play(FadeIn(card, shift=LEFT * 0.3))

    # 5 ---------------------------------------------------------------
    def preprocessing(self):
        self.section(notes="The raw screen is 320 by 224 in colour. We shrink it to 84 by 84 gray: about "
                        "30 times fewer numbers, and Sonic is still clearly visible.")
        h = heading("3", "What the agent sees")
        full = picture("full.png", 3.6).move_to(LEFT * 3.6 + UP * 0.2)
        cap1 = T("320 × 224 colour  ·  215,040 numbers", 24, MUTED).next_to(full, DOWN, buff=0.25)
        gray = picture("gray84.png", 2.6).move_to(RIGHT * 3.0 + UP * 0.2)
        cap2 = T("84 × 84 gray  ·  7,056 numbers", 24, MUTED).next_to(gray, DOWN, buff=0.25)
        arr = Arrow(full.get_right(), gray.get_left(), buff=0.3, color=INK, stroke_width=4)
        self.play(FadeIn(h), FadeIn(full), FadeIn(cap1))
        self.play(Create(arr), FadeIn(gray, shift=RIGHT * 0.3), FadeIn(cap2))

        self.next_slide(notes="One frame doesn't show which way things move, so we stack the last 4. Each "
                        "agent step lasts 4 frames, and with probability one quarter the previous button "
                        "stays held for a frame: sticky actions, so it can't memorize exact timings. "
                        "And instead of 12 buttons the agent chooses among 7 useful combinations.")
        self.play(FadeOut(full), FadeOut(cap1), FadeOut(arr), FadeOut(cap2), FadeOut(gray))
        frames = Group(*[picture(f"stack{i}.png", 2.3) for i in range(4)])
        for i, f in enumerate(frames):
            f.move_to(LEFT * 4.2 + RIGHT * 0.45 * i + DOWN * 0.35 * i + UP * 0.9)
        lab = T("last 4 frames stacked → motion", 24, MUTED).next_to(frames, DOWN, buff=0.3)
        self.play(LaggedStart(*[FadeIn(f, shift=RIGHT * 0.2) for f in frames], lag_ratio=0.3), FadeIn(lab))
        pts = bullets(["1 step = 4 frames (15 decisions / s)", "sticky actions: p = 0.25",
                       "7 button combos, not 2¹² = 4,096", "episode limit: 5 minutes"], 28)
        pts.to_edge(RIGHT, buff=0.9).shift(UP * 0.2)
        self.play(LaggedStart(*[FadeIn(p, shift=LEFT * 0.2) for p in pts], lag_ratio=0.3), run_time=2)

    # 6 ---------------------------------------------------------------
    def reward(self):
        self.section(notes="The reward is progress to the right, as a fraction of the act, times 9000. "
                        "That's the 2018 OpenAI Retro Contest's score, so we can compare. Its sum is where "
                        "you end up, so going back is punished. For training I pay only for new ground, "
                        "the furthest point so far, so exploring backwards to get round an obstacle costs "
                        "nothing.")
        h = heading("4", "The reward: progress to the right")
        L, x0, y = 11.0, -5.5, -0.6
        track = Line([x0, y, 0], [x0 + L, y, 0], color=MUTED, stroke_width=6)
        flag = VGroup(Line([x0 + L, y, 0], [x0 + L, y + 0.9, 0], color=INK, stroke_width=3),
                      T("end of act", 22, MUTED).move_to([x0 + L - 0.3, y + 1.15, 0]))
        x, best = ValueTracker(0.0), ValueTracker(0.0)
        best.add_updater(lambda m: m.set_value(max(m.get_value(), x.get_value())))
        far = always_redraw(lambda: Rectangle(width=max(L * best.get_value(), 0.001), height=0.16,
                                              stroke_width=0, fill_color=GOLD, fill_opacity=1)
                            .move_to([x0 + L * best.get_value() / 2, y, 0]))
        sonic = always_redraw(lambda: Dot([x0 + L * x.get_value(), y + 0.32, 0], radius=0.2, color=COBALT))
        n1 = DecimalNumber(0, num_decimal_places=0, group_with_commas=True, font_size=56, color=INK)
        n1.add_updater(lambda m: m.set_value(9000 * x.get_value()))
        n2 = DecimalNumber(0, num_decimal_places=0, group_with_commas=True, font_size=56, color=GOLD)
        n2.add_updater(lambda m: m.set_value(9000 * best.get_value()))
        c1 = VGroup(T("contest score (where you are)", 24, MUTED), n1).arrange(DOWN, buff=0.15)
        c2 = VGroup(T("training reward (new ground only)", 24, MUTED), n2).arrange(DOWN, buff=0.15)
        VGroup(c1, c2).arrange(RIGHT, buff=2.0).move_to(UP * 1.6)
        eq = M(r"r_t = 9000 \cdot \frac{\Delta x_t}{x_{\text{end}} - x_0}", 40, MUTED).to_edge(DOWN, buff=0.6)
        self.add(best)
        self.play(FadeIn(h), Create(track), FadeIn(flag), FadeIn(c1), FadeIn(c2), FadeIn(eq))
        self.add(far, sonic)
        self.play(x.animate.set_value(0.42), run_time=2.2, rate_func=smooth)
        self.play(x.animate.set_value(0.24), run_time=1.4, rate_func=smooth)
        self.play(x.animate.set_value(0.68), run_time=2.2, rate_func=smooth)
        n1.clear_updaters(), n2.clear_updaters(), best.clear_updaters()
        self.remove(best)

        self.next_slide(notes="Two lessons from this step. The reward has to be scaled down by 100 or the "
                        "value loss swamps everything. And a reward bug looks exactly like an agent bug, "
                        "so I wrote checks that replay scripted runs and compare totals before training.")
        tips = bullets(["scaled × 0.01 so value targets stay small",
                        "checked with scripted runs before any training"], 28, MUTED)
        tips.next_to(eq, UP, buff=0.5)
        self.play(FadeIn(tips, shift=UP * 0.2))

    # 7 ---------------------------------------------------------------
    def ppo(self):
        self.section(notes="The learner is PPO. Policy gradient methods push up the probability of "
                        "actions that turned out better than expected, the advantage. PPO's trick is the "
                        "ratio between new and old probability, clipped, so one batch of data can't push "
                        "the policy too far.")
        h = heading("5", "The learner: PPO")
        ratio = M(r"\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}", 42)
        obj = M(r"L(\theta) = \mathbb{E}\Big[\min\big(\rho_t A_t,\; \operatorname{clip}(\rho_t, 1-\epsilon, "
                r"1+\epsilon)\, A_t\big)\Big]", 36)
        VGroup(ratio, obj).arrange(DOWN, buff=0.35).next_to(h, DOWN, buff=0.45).set_x(0)
        self.play(FadeIn(h), Write(ratio))
        self.play(Write(obj))

        self.next_slide(notes="Here's the clipped objective as a function of the ratio. With a positive "
                        "advantage it stops paying once the ratio passes 1 plus epsilon; with a negative one "
                        "it stops below 1 minus epsilon. We use epsilon 0.1, advantages from GAE, and 8 "
                        "copies of the game in parallel.")
        eps = 0.1
        plots = VGroup()
        for sign, color, name in ((1, TEAL, "A > 0"), (-1, RED, "A < 0")):
            ax = Axes(x_range=[0.6, 1.4, 0.2], y_range=[-1.5, 1.5, 0.5], x_length=3.8, y_length=2.4,
                      axis_config={"color": MUTED, "include_tip": False, "stroke_width": 2})
            ax.y_axis.set_opacity(0)
            f = lambda r, s=sign: min(r * s, float(np.clip(r, 1 - eps, 1 + eps)) * s)  # noqa: E731
            g = ax.plot(f, x_range=[0.6, 1.4, 0.005], color=color, stroke_width=5)
            one = DashedLine(ax.c2p(1, -1.5), ax.c2p(1, 1.5), color=MUTED, stroke_width=2)
            lab = T(name, 26, color, "BOLD").next_to(ax, UP, buff=0.1)
            xl = T("ratio ρ", 20, MUTED).next_to(ax, DOWN, buff=0.1)
            plots.add(VGroup(ax, one, g, lab, xl))
        side = bullets(["ε = 0.1", "GAE: γ = 0.99, λ = 0.95", "8 games × 512 steps", "4 epochs per batch"],
                       24, MUTED)
        VGroup(plots.arrange(RIGHT, buff=0.8), side).arrange(RIGHT, buff=0.8).to_edge(DOWN, buff=0.45)
        for p in plots:
            self.play(Create(p[0]), Create(p[1]), FadeIn(p[3]), FadeIn(p[4]), run_time=0.7)
            self.play(Create(p[2]), run_time=1.2)
        self.play(FadeIn(side, shift=LEFT * 0.2))

    # 8 ---------------------------------------------------------------
    def network(self):
        self.section(notes="The network is the convolutional network from DeepMind's Atari work: three "
                        "convolutions and a dense layer, then two heads. The policy head gives "
                        "probabilities for the 7 actions, the value head predicts the return, which PPO "
                        "needs for advantages. About 1.7 million weights, shared by both heads.")
        h = heading("6", "The network")
        specs = [("Input", "84×84×4", MUTED), ("Conv 8×8 /4", "20×20×32", COBALT), ("Conv 4×4 /2", "9×9×64", COBALT),
                 ("Conv 3×3 /1", "7×7×64", COBALT), ("Dense", "512", COBALT)]
        blocks = VGroup(*[box(n, 1.85, 1.2, c, s, 22) for n, s, c in specs]).arrange(RIGHT, buff=0.3)
        heads = VGroup(box("Policy", 1.9, 1.0, TEAL, "7 action probs", 22),
                       box("Value", 1.9, 1.0, GOLD, "V(s)", 22)).arrange(DOWN, buff=0.5)
        heads.next_to(blocks, RIGHT, buff=0.7)
        VGroup(blocks, heads).move_to(UP * 0.4)
        links = VGroup(*[Arrow(blocks[i].get_right(), blocks[i + 1].get_left(), buff=0.05, color=MUTED,
                               stroke_width=3, max_tip_length_to_length_ratio=0.4) for i in range(4)])
        hl = VGroup(*[Arrow(blocks[-1].get_right(), hd.get_left(), buff=0.08, color=MUTED, stroke_width=3)
                      for hd in heads])
        self.play(FadeIn(h))
        self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in blocks], lag_ratio=0.2), Create(links),
                  run_time=2)
        self.play(Create(hl), FadeIn(heads, shift=RIGHT * 0.2))
        pulse = Dot(radius=0.13, color=GOLD).move_to(blocks[0])
        self.play(FadeIn(pulse))
        for b in [*blocks[1:], heads[0]]:
            self.play(pulse.animate.move_to(b), run_time=0.35)
        self.play(Indicate(heads[0], color=TEAL), FadeOut(pulse))
        note = T("≈ 1.7 M weights  ·  trains at ≈ 1,800 steps / s on one GPU", 26, MUTED).to_edge(DOWN, buff=0.9)
        self.play(FadeIn(note))

    # 9 ---------------------------------------------------------------
    def training(self):
        self.section(notes="First run: one million steps on Green Hill Act 1, nine minutes. The score "
                        "climbs from random play, around 300, to over 4,000 within about half a million "
                        "steps, then plateaus.")
        h = heading("7", "First run: Green Hill 1, 1 million steps")
        curve = json.loads((A / "curve_1m.json").read_text())
        ax = Axes(x_range=[0, 1_000_000, 200_000], y_range=[0, 5000, 1000], x_length=8.0, y_length=4.4,
                  axis_config={"color": MUTED, "include_tip": False, "stroke_width": 2})
        ax.to_edge(LEFT, buff=1.3).shift(DOWN * 0.5)
        xt = VGroup(*[T(f"{v // 1000}k" if v else "0", 20, MUTED).next_to(ax.c2p(v, 0), DOWN, buff=0.15)
                      for v in range(0, 1_000_001, 200_000)])
        yt = VGroup(*[T(fmt(v), 20, MUTED).next_to(ax.c2p(0, v), LEFT, buff=0.15) for v in range(0, 5001, 1000)])
        grid = VGroup(*[Line(ax.c2p(0, v), ax.c2p(1_000_000, v), color=PANEL, stroke_width=2)
                        for v in range(1000, 5001, 1000)])
        line = VMobject(color=COBALT, stroke_width=4).set_points_as_corners([ax.c2p(s, r) for s, r in curve])
        rand = DashedLine(ax.c2p(0, 331), ax.c2p(1_000_000, 331), color=MUTED, stroke_width=2)
        rl = T("random play ≈ 331", 20, MUTED).next_to(ax.c2p(1_000_000, 331), UP, buff=0.1).shift(LEFT * 1.0)
        yl = T("score per episode", 22, MUTED).next_to(ax, UP, buff=0.2).align_to(ax, LEFT)
        self.play(FadeIn(h), Create(ax), FadeIn(xt), FadeIn(yt), FadeIn(grid), FadeIn(yl))
        self.play(Create(rand), FadeIn(rl))
        self.play(Create(line), run_time=3, rate_func=linear)
        res = VGroup(T("Evaluation, 10 episodes", 24, MUTED), T("4,424 ± 200", 54, GOLD, "BOLD"),
                     T("9.3 minutes of training", 24, MUTED)).arrange(DOWN, buff=0.2)
        res.to_edge(RIGHT, buff=0.5).shift(DOWN * 0.6)
        self.play(FadeIn(res, shift=LEFT * 0.2))

        self.next_slide(notes="It never finishes the act. Half the episodes die at a row of spikes, the other "
                        "half get stuck rolling back and forth in the loops until the five minutes run out.")
        self.play(FadeOut(VGroup(ax, xt, yt, grid, line, rand, rl, yl, res)))
        sp, lo = picture("spikes.png", 3.6), picture("loop.png", 3.6)
        Group(sp, lo).arrange(RIGHT, buff=0.8).shift(UP * 0.1)
        c1 = T("half the episodes: spikes at x ≈ 4,025", 24, MUTED).next_to(sp, DOWN, buff=0.25)
        c2 = T("the other half: stuck in loops, x ≈ 5,570", 24, MUTED).next_to(lo, DOWN, buff=0.25)
        self.play(FadeIn(sp), FadeIn(c1))
        self.play(FadeIn(lo), FadeIn(c2))

    # 10 --------------------------------------------------------------
    def generalization(self):
        self.next_slide(notes="Now the real question. Does it know how to play Sonic, or does it know Green "
                        "Hill 1? Sonic 1 has 17 acts across 6 zones. Following the 2018 contest, 4 acts are "
                        "held out as a test: never trained on, looked at only at the end.")
        h = heading("8", "Does it generalize?")
        zones = picture("zones.png", 3.3).next_to(h, DOWN, buff=0.5).set_x(0)
        split = T("17 acts in 6 zones  ·  13 to train on  ·  4 held out as the test", 28,
                  MUTED).next_to(zones, DOWN, buff=0.35)
        self.play(FadeIn(h), FadeIn(zones), FadeIn(split))

        self.next_slide(notes="Three agents, scored on the training acts and the test acts. The Green Hill "
                        "specialist scores about 2,000 on both, well above random. Then I trained one agent "
                        "jointly on all 13 training acts for 10 million steps. It's better on the training "
                        "acts, 2,422, but on the test acts it drops to 921: less than half the specialist. "
                        "Better at home, worse abroad.")
        self.play(FadeOut(zones), split.animate.scale(0.85).next_to(h, DOWN, buff=0.35).align_to(h, LEFT))
        data = [("Random", 666, 457), ("Green Hill 1 agent\n1M steps, 1 act", 1991, 1999),
                ("Joint agent\n10M steps, 13 acts", 2422, 921)]
        base_y, scale, bw = -2.6, 1.6 / 1000, 0.9
        bars, labels = VGroup(), VGroup()
        for i, (name, tr, te) in enumerate(data):
            cx = -4.0 + i * 4.0
            for j, (v, c) in enumerate(((tr, COBALT), (te, GOLD))):
                r = Rectangle(width=bw, height=v * scale, stroke_width=0, fill_color=c, fill_opacity=1)
                r.move_to([cx + (j - 0.5) * (bw + 0.12), base_y + v * scale / 2, 0])
                n = T(fmt(v), 24, INK, "BOLD").next_to(r, UP, buff=0.1)
                bars.add(VGroup(r, n))
            labels.add(T(name, 22, MUTED).move_to([cx, base_y - 0.5, 0]))
        axis = Line([-6.2, base_y, 0], [6.2, base_y, 0], color=MUTED, stroke_width=2)
        legend = VGroup(VGroup(Rectangle(width=0.3, height=0.3, fill_color=COBALT, fill_opacity=1, stroke_width=0),
                               T("training acts", 22, MUTED)).arrange(RIGHT, buff=0.15),
                        VGroup(Rectangle(width=0.3, height=0.3, fill_color=GOLD, fill_opacity=1, stroke_width=0),
                               T("unseen test acts", 22, MUTED)).arrange(RIGHT, buff=0.15)
                        ).arrange(RIGHT, buff=0.6).to_corner(UR, buff=0.7)
        self.play(Create(axis), FadeIn(labels), FadeIn(legend))
        for k in range(0, 6, 2):
            self.play(*[GrowFromEdge(bars[k + j][0], DOWN) for j in (0, 1)],
                      *[FadeIn(bars[k + j][1]) for j in (0, 1)], run_time=0.9)
        self.play(Indicate(bars[5], color=RED, scale_factor=1.15))

    # 11 --------------------------------------------------------------
    def overfitting(self):
        self.section(notes="The joint run saved a checkpoint every million steps, so I scored each one. "
                        "The test score peaks at 2 million steps, 1,741, then falls, while the training score "
                        "keeps holding up. Textbook overfitting: 13 acts aren't enough variety, and the "
                        "network starts memorizing them.")
        h = heading("9", "Overfitting: more training, worse on new acts")
        ck = json.loads((A / "ckpt.json").read_text())
        ax = Axes(x_range=[0, 10, 2], y_range=[0, 3000, 1000], x_length=9.5, y_length=4.4,
                  axis_config={"color": MUTED, "include_tip": False, "stroke_width": 2})
        ax.shift(DOWN * 0.3 + LEFT * 0.6)
        xt = VGroup(*[T(f"{v}M" if v else "0", 20, MUTED).next_to(ax.c2p(v, 0), DOWN, buff=0.15) for v in range(0, 11, 2)])
        yt = VGroup(*[T(fmt(v), 20, MUTED).next_to(ax.c2p(0, v), LEFT, buff=0.15) for v in range(0, 3001, 1000)])
        lines = VGroup()
        for idx, c, name in ((1, COBALT, "training acts"), (2, GOLD, "test acts")):
            pts = [ax.c2p(row[0] / 1e6, row[idx]) for row in ck]
            ln = VMobject(color=c, stroke_width=5).set_points_as_corners(pts)
            dots = VGroup(*[Dot(p, radius=0.07, color=c) for p in pts])
            lab = T(name, 22, c, "BOLD").next_to(pts[-1], RIGHT, buff=0.2)
            lines.add(VGroup(ln, dots, lab))
        self.play(FadeIn(h), Create(ax), FadeIn(xt), FadeIn(yt))
        for g in lines:
            self.play(Create(g[0]), FadeIn(g[1]), run_time=2.2, rate_func=linear)
            self.play(FadeIn(g[2]))
        peak = ax.c2p(2, ck[1][2])
        ring = Dot(peak, radius=0.2, color=GOLD, fill_opacity=0).set_stroke(GOLD, 3)
        note = T("test peaks at 2M: 1,741", 24, GOLD).move_to(ax.c2p(2.6, 350))
        pointer = DashedLine(note.get_top() + UP * 0.08 + LEFT * (note.width / 2 - 0.0) + RIGHT * 0.0,
                             ring.get_bottom(), color=GOLD, stroke_width=2)
        pointer.put_start_and_end_on(ax.c2p(2, 520), ring.get_bottom())
        self.play(Create(ring), Create(pointer), FadeIn(note))

        self.next_slide(notes="Why not just keep the 2 million checkpoint? Because we only know it's best by "
                        "looking at the test acts, and then they're no longer unseen. The honest fix is a "
                        "separate set of validation acts to choose by. That's the next step.")
        warn = T("We can't just pick 2M: that choice would use the test acts.", 28, RED)
        warn.to_edge(DOWN, buff=0.25)
        self.play(FadeIn(warn, shift=UP * 0.2))

    # 12 --------------------------------------------------------------
    def finetuning(self):
        self.section(notes="The contest allowed 1 million steps of training on each test act. Starting "
                        "from the joint agent beats starting from scratch on 3 of 4 acts, about 20 percent "
                        "on average. The exception is Star Light 3: the joint agent's bad jump is a habit it "
                        "first has to unlearn. That's negative transfer.")
        h = heading("10", "Fine-tuning: 1M steps on each test act")
        data = [("Green Hill 2", 1965, 2531), ("Spring Yard 1", 2768, 4276), ("Star Light 3", 2680, 2553),
                ("Scrap Brain 1", 1711, 1958), ("Mean", 2281, 2829)]
        base_y, scale, bw = -2.3, 0.95 / 1000, 0.75
        bars, labels = VGroup(), VGroup()
        for i, (name, sc, ft) in enumerate(data):
            cx = -5.2 + i * 2.6 + (0.3 if name == "Mean" else 0)
            for j, (v, c) in enumerate(((sc, MUTED), (ft, TEAL))):
                r = Rectangle(width=bw, height=v * scale, stroke_width=0, fill_color=c, fill_opacity=1)
                r.move_to([cx + (j - 0.5) * (bw + 0.1), base_y + v * scale / 2, 0])
                n = T(fmt(v), 20, INK, "BOLD").next_to(r, UP, buff=0.08)
                bars.add(VGroup(r, n))
            labels.add(T(name, 22, INK if name == "Mean" else MUTED, "BOLD" if name == "Mean" else "NORMAL")
                       .move_to([cx, base_y - 0.35, 0]))
        axis = Line([-6.6, base_y, 0], [6.6, base_y, 0], color=MUTED, stroke_width=2)
        legend = VGroup(VGroup(Rectangle(width=0.3, height=0.3, fill_color=MUTED, fill_opacity=1, stroke_width=0),
                               T("from scratch", 22, MUTED)).arrange(RIGHT, buff=0.15),
                        VGroup(Rectangle(width=0.3, height=0.3, fill_color=TEAL, fill_opacity=1, stroke_width=0),
                               T("fine-tuned from the joint agent", 22, MUTED)).arrange(RIGHT, buff=0.15)
                        ).arrange(RIGHT, buff=0.6).move_to([0, base_y - 0.95, 0])
        self.play(FadeIn(h), Create(axis), FadeIn(labels), FadeIn(legend))
        self.play(LaggedStart(*[AnimationGroup(GrowFromEdge(b[0], DOWN), FadeIn(b[1])) for b in bars], lag_ratio=0.12), run_time=3)
        neg = T("negative transfer", 22, RED).next_to(VGroup(bars[4], bars[5]), UP, buff=0.25)
        self.play(Indicate(bars[5], color=RED), FadeIn(neg))

    # 13 --------------------------------------------------------------
    def closing(self):
        self.next_slide(notes="What I took away. A working pipeline gets a competent single-level player in "
                        "nine minutes of training. But generalization is the hard part: the contest's best "
                        "entries also stayed far below humans. Next: validation acts with early stopping, "
                        "data augmentation, and more levels from Sonic 2.")
        h = heading("", "What we learned, and what's next")
        left = VGroup(T("Learned", 28, GOLD, "BOLD"),
                      bullets(["9 minutes of PPO: a decent Green Hill 1 player",
                               "check the environment and reward before training",
                               "13 acts aren't enough: joint training overfits",
                               "pretraining helps on new acts, mostly"], 26)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        right = VGroup(T("Next", 28, TEAL, "BOLD"),
                       bullets(["validation acts + early stopping",
                                "data augmentation: random shift, contrast",
                                "more variety: Sonic 2's acts",
                                "a deeper network (IMPALA)"], 26)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        VGroup(left, right).arrange(RIGHT, buff=1.2, aligned_edge=UP).next_to(h, DOWN, buff=0.8).set_x(0)
        self.play(FadeIn(h), FadeIn(left[0]))
        self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in left[1]], lag_ratio=0.3), run_time=1.8)
        self.play(FadeIn(right[0]))
        self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in right[1]], lag_ratio=0.3), run_time=1.8)

        self.next_slide(notes="Thanks. Happy to take questions.")
        self.play(FadeOut(Group(*self.mobjects)))
        thanks = VGroup(T("Thank you", 72, INK, "BOLD"), T("Questions?", 36, MUTED)).arrange(DOWN, buff=0.4)
        self.play(Write(thanks[0]), FadeIn(thanks[1], shift=UP * 0.2))
        self.wait(0.5)

