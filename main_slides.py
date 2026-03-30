from manim import *
from manim_slides import Slide
import numpy as np
import random


# ── Colors ────────────────────────────────────────────────────────────
proton_color = RED_C
neutron_color = BLUE_C
electron_color = YELLOW_C
positron_color = MAROON_C


# ── Helper functions ──────────────────────────────────────────────────
def make_photon(start, end, n_waves=6, amplitude=0.15, add_arrow=False, tail=0.3):
    start = np.array(start)
    end = np.array(end)
    direction = end - start
    length = np.linalg.norm(direction)
    unit = direction / length
    perp = np.array([-unit[1], unit[0], 0])
    wave_start = start + unit * tail
    wave_end = end - unit * tail
    points = []
    for i in np.linspace(0, 1, 200):
        along = wave_start + i * (wave_end - wave_start)
        offset = amplitude * np.sin(i * n_waves * 2 * PI)
        points.append(along + offset * perp)
    line = VMobject().set_points_smoothly(points).set_color(WHITE)
    head_line = Line(start, wave_start, color=WHITE)
    if not add_arrow:
        tail_line = Line(wave_end, end, color=WHITE)
        return VGroup(head_line, line, tail_line)
    tail_line = Line(wave_end, end - unit * 0.12, color=WHITE)
    tip = Triangle(color=WHITE, fill_opacity=1, stroke_width=0)
    tip.scale(0.12)
    tip.rotate(-PI / 2)
    tip.rotate(np.arctan2(unit[1], unit[0]))
    tip.move_to(end - unit * 0.06)
    return VGroup(head_line, line, tail_line, tip)


def make_arc_photon(
    start,
    end,
    angle=PI / 2,
    n_waves=6,
    amplitude=0.15,
    add_arrow=False,
    tail=0.3,
    head=0.3,
):
    start = np.array(start)
    end = np.array(end)
    mid = (start + end) / 2
    chord = end - start
    chord_len = np.linalg.norm(chord)

    # guard: chord too short to draw anything meaningful
    if chord_len < 0.4:
        return VGroup(VMobject())

    unit = chord / chord_len
    perp = np.array([-unit[1], unit[0], 0])
    radius = chord_len / (2 * np.sin(angle / 2))
    center = mid - perp * radius * np.cos(angle / 2)

    start_angle = np.arctan2((start - center)[1], (start - center)[0])
    end_angle = np.arctan2((end - center)[1], (end - center)[0])
    if end_angle - start_angle > PI:
        end_angle -= 2 * PI
    elif start_angle - end_angle > PI:
        start_angle -= 2 * PI

    ts = np.linspace(0, 1, 400)
    arc_points = np.array(
        [
            center
            + radius
            * np.array(
                [
                    np.cos(start_angle + t * (end_angle - start_angle)),
                    np.sin(start_angle + t * (end_angle - start_angle)),
                    0,
                ]
            )
            for t in ts
        ]
    )

    def arc_perp(t):
        a = start_angle + t * (end_angle - start_angle)
        tangent = np.array([-np.sin(a), np.cos(a), 0]) * np.sign(
            end_angle - start_angle
        )
        return np.array([-tangent[1], tangent[0], 0])

    # clamp head/tail so they never exceed chord_len
    safe_head = min(head, chord_len * 0.35)
    safe_tail = min(tail, chord_len * 0.35)

    head_idx = int(safe_head / chord_len * 400)
    tail_idx = int((1 - safe_tail / chord_len) * 400)

    # guard: wave slice is empty
    if tail_idx <= head_idx + 2:
        return VGroup(VMobject())

    wave_ts = ts[head_idx:tail_idx]
    wave_points = []
    for j, t in enumerate(wave_ts):
        frac = j / max(len(wave_ts) - 1, 1)
        a = start_angle + t * (end_angle - start_angle)
        pt = center + radius * np.array([np.cos(a), np.sin(a), 0])
        perp_t = arc_perp(t)
        offset = amplitude * np.sin(frac * n_waves * 2 * PI)
        wave_points.append(pt + offset * perp_t)

    # guard: too few points for smooth curve
    if len(wave_points) < 4:
        return VGroup(VMobject())

    line = VMobject().set_points_smoothly(wave_points).set_color(WHITE)
    head_line = (
        VMobject().set_points_smoothly(arc_points[:head_idx].tolist()).set_color(WHITE)
        if head_idx > 1
        else VMobject()
    )
    tail_line = (
        VMobject().set_points_smoothly(arc_points[tail_idx:].tolist()).set_color(WHITE)
        if len(arc_points) - tail_idx > 1
        else VMobject()
    )

    if not add_arrow:
        return VGroup(head_line, line, tail_line)

    tail_line = (
        VMobject()
        .set_points_smoothly(arc_points[tail_idx:-8].tolist())
        .set_color(WHITE)
        if len(arc_points) - tail_idx > 9
        else VMobject()
    )
    end_a = start_angle + (end_angle - start_angle)
    tip_dir = np.array([-np.sin(end_a), np.cos(end_a), 0]) * np.sign(
        end_angle - start_angle
    )
    tip_angle = np.arctan2(tip_dir[1], tip_dir[0])
    tip = Triangle(color=WHITE, fill_opacity=1, stroke_width=0)
    tip.scale(0.12)
    tip.rotate(-PI / 2)
    tip.rotate(tip_angle)
    tip.move_to(arc_points[-1] - tip_dir * 0.06)
    return VGroup(head_line, line, tail_line, tip)


def make_electron(radius=0.13):
    e = Circle(radius=radius, color=electron_color, fill_opacity=1, stroke_width=0)
    e.set_fill(electron_color)
    return e


def make_positron(radius=0.13):
    e = Circle(radius=radius, color=positron_color, fill_opacity=1, stroke_width=0)
    e.set_fill(positron_color)
    return e


def make_virtual_pair(pos):
    e = make_electron()
    p = make_positron()
    angle = random.random() * 2 * np.pi
    circle = Circle(radius=0.4, color=WHITE)
    e.move_to(0.15 * np.sin(angle) * UP + 0.15 * np.cos(angle) * RIGHT)
    p.move_to(0.15 * np.sin(angle + np.pi) * UP + 0.15 * np.cos(angle + np.pi) * RIGHT)
    vp_pair = VGroup(e, p, circle)
    vp_pair.move_to(pos[0] + pos[1])
    return vp_pair, angle


def create_glow(vmobject, rad=1, col=YELLOW):
    glow_group = VGroup()
    for idx in range(120):
        new_circle = Circle(
            radius=rad * (1.002 ** (idx**2)) / 400,
            stroke_opacity=0,
            fill_color=col,
            fill_opacity=0.2 - idx / 300,
        ).move_to(vmobject)
        glow_group.add(new_circle)
    return glow_group


def make_arrow_tip(pos, direction, color=WHITE, size=0.12):
    direction = np.array(direction)
    unit = direction / np.linalg.norm(direction)
    angle = np.arctan2(unit[1], unit[0])
    tip = Triangle(color=color, fill_opacity=1, stroke_width=0)
    tip.scale(size)
    tip.rotate(-PI / 2)
    tip.rotate(angle)
    tip.move_to(pos)
    return tip


def legend_item(color, label):
    dot = Circle(radius=0.15, color=color, fill_opacity=1, stroke_width=0)
    dot.set_fill(color)
    txt = Text(label, font_size=22, color=color)
    txt.next_to(dot, RIGHT, buff=0.15)
    return VGroup(dot, txt)


class Opening_Slide(Slide):

    def construct(self):

        # ── Subtle particle dots in background ───────────────────────────────
        particles = VGroup()
        positions = [
            [-6, 3, 0],
            [5.5, 3.2, 0],
            [-5, -2.5, 0],
            [6, -2, 0],
            [-3, 3.5, 0],
            [3.5, -3, 0],
            [-6.5, 0, 0],
            [6.5, 1, 0],
            [0, -3.8, 0],
            [2, 3.8, 0],
            [-4.5, -3.5, 0],
            [4.5, 2.5, 0],
        ]
        for pos in positions:
            dot = Dot(np.array(pos), radius=0.04, color=YELLOW_A)
            dot.set_opacity(0.35)
            particles.add(dot)

        # ── Thin orbit rings in background ───────────────────────────────────
        bg_orbit1 = Ellipse(
            width=14, height=5, color=BLUE_E, stroke_width=0.5, stroke_opacity=0.8
        )
        bg_orbit2 = Ellipse(
            width=14, height=5, color=BLUE_E, stroke_width=0.5, stroke_opacity=0.8
        ).rotate(PI / 3)
        bg_orbit3 = Ellipse(
            width=14, height=5, color=BLUE_E, stroke_width=0.5, stroke_opacity=0.8
        ).rotate(2 * PI / 3)
        bg_orbits = VGroup(bg_orbit1, bg_orbit2, bg_orbit3)

        # ── Horizontal separator lines ────────────────────────────────────────
        line_top = Line(
            5 * LEFT, 5 * RIGHT, color=WHITE, stroke_width=0.8, stroke_opacity=0.5
        )
        line_bot = Line(
            5 * LEFT, 5 * RIGHT, color=WHITE, stroke_width=0.8, stroke_opacity=0.5
        )

        # ── Logo ─────────────────────────────────────────────────────────────
        logo = ImageMobject("images/pax-logo.png")
        logo.set_height(3.5)
        logo.move_to(0.4 * UP)

        line_top.next_to(logo, DOWN)
        line_bot.next_to(line_top, DOWN)

        # ── Subtitle ─────────────────────────────────────────────────────────
        subtitle = Text(
            "Precision spectroscopy of antiprotonic atoms",
            font_size=28,
            color=BLUE_B,
            weight=NORMAL,
        )
        subtitle.next_to(line_bot, DOWN)

        # ── Author / date line ────────────────────────────────────────────────
        author = Tex(
            r"Gonçalo Baptista  -  2026",
            font_size=20,
            color=GREY_B,
        )
        author.next_to(subtitle, DOWN)

        # ── Animate ───────────────────────────────────────────────────────────

        self.play(
            Create(bg_orbits, run_time=1.5),
            LaggedStart(*[GrowFromCenter(p) for p in particles], lag_ratio=0.08),
            auto_next=False,
        )
        self.play(FadeIn(logo, scale=0.92), run_time=1.2, auto_next=False)
        self.play(
            Create(line_top),
            Create(line_bot),
            run_time=0.8,
            auto_next=False,
        )
        self.play(
            FadeIn(subtitle, shift=0.2 * UP),
            run_time=0.8,
            auto_next=False,
        )
        self.play(FadeIn(author, shift=0.1 * UP), run_time=0.6, auto_next=False)
        self.next_slide()

        # self.wait(2)
        self.play(FadeOut(*self.mobjects), run_time=1.0)
        self.next_slide()


class Intro_QED_Slide(Slide):
    def construct(self):

        # grid = NumberPlane(
        #     x_range=[-8, 8, 1],
        #     y_range=[-5, 5, 1],
        #     background_line_style={"stroke_opacity": 0.3},
        #     axis_config={"stroke_opacity": 0.5},
        #     faded_line_ratio=2,
        # )
        # self.add(grid)

        # ── Slide indicator ────────────────────────────────────────────────
        self.slide_index = 1

        self.slide_indicator = Text(
            f"{self.slide_index}",
            font_size=28,
            color=GREY_B,
        ).to_corner(DR, buff=0.3)

        self.add(self.slide_indicator)

        def update_slide_indicator():
            new = Text(
                f"{self.slide_index}",
                font_size=28,
                color=GREY_B,
            ).to_corner(DR, buff=0.3)

            self.play(Transform(self.slide_indicator, new), run_time=0.2)

        # ── Nucleus ───────────────────────────────────────────────────────────
        r = 0.3
        offsets = [
            np.array([0, 0, 0]),
            *[
                np.array([r * np.cos(2 * PI * i / 5), r * np.sin(2 * PI * i / 5), 0])
                for i in range(5)
            ],
            *[
                np.array(
                    [
                        2 * r * np.cos(2 * PI * i / 6 + PI / 6),
                        2 * r * np.sin(2 * PI * i / 6 + PI / 6),
                        0,
                    ]
                )
                for i in range(6)
            ],
        ][::-1]
        types = ["n", "p", "n", "p", "n", "p", "n", "p", "n", "p", "n", "p"]

        nucleons = VGroup()
        for i, (offset, kind) in enumerate(zip(offsets, types)):
            color = proton_color if kind == "p" else neutron_color
            ball = Circle(radius=0.28, color=color, fill_opacity=1, stroke_width=0)
            ball.set_fill(color)
            highlight = Circle(
                radius=0.10, color=WHITE, fill_opacity=0.2, stroke_width=0
            )
            ball.move_to(offset)
            highlight.move_to(offset + UP * 0.10 + LEFT * 0.07)
            nucleons.add(ball, highlight)
        nucleons.move_to(ORIGIN).scale(0.3)

        # ── Orbit ellipses ────────────────────────────────────────────────────
        orbit_color = GREY

        def make_orbit():
            return Ellipse(
                width=5.0,
                height=1.8,
                color=orbit_color,
                stroke_opacity=0.4,
                stroke_width=1.2,
            )

        orbit1 = make_orbit()
        orbit2 = make_orbit().rotate(PI / 3)
        orbit3 = make_orbit().rotate(2 * PI / 3)

        # ── Electrons ─────────────────────────────────────────────────────────
        e1a = make_electron(radius=0.07)
        e1b = make_electron(radius=0.07)
        e2a = make_electron(radius=0.07)
        e2b = make_electron(radius=0.07)
        e3a = make_electron(radius=0.07)
        e3b = make_electron(radius=0.07)

        # ── Legend ────────────────────────────────────────────────────────────
        leg_p = legend_item(proton_color, "proton")
        leg_n = legend_item(neutron_color, "neutron")
        leg_e = legend_item(electron_color, "electron")
        legend = VGroup(leg_p, leg_n, leg_e)
        legend.arrange(RIGHT, buff=0.5)
        legend.to_edge(DOWN, buff=0.4)

        # ── Ellipse math ──────────────────────────────────────────────────────
        def ellipse_point(a, b, tilt, t):
            u = np.array([np.cos(tilt), np.sin(tilt), 0])
            v = np.array([-np.sin(tilt), np.cos(tilt), 0])
            return a * np.cos(t) * u + b * np.sin(t) * v

        a, b = 2.5, 0.9

        def orbit_updater(electron, tilt, speed, phase):
            def updater(mob, dt):
                updater.t = getattr(updater, "t", phase) + dt * speed
                mob.move_to(ellipse_point(a, b, tilt, updater.t))

            return updater

        # ════════════════════════════════════════════════════════════════════
        # SLIDE 1 — atom appears
        # ════════════════════════════════════════════════════════════════════
        self.play(GrowFromCenter(nucleons))
        self.next_slide()
        self.play(Create(orbit1), Create(orbit2), Create(orbit3), run_time=1.0)
        self.play(FadeIn(legend, shift=UP * 0.2), run_time=0.6)
        self.next_slide()

        for e, tilt, start in [
            (e1a, 0, 0),
            (e1b, 0, PI),
            (e2a, PI / 3, 0),
            (e2b, PI / 3, PI),
            (e3a, 2 * PI / 3, 0),
            (e3b, 2 * PI / 3, PI),
        ]:
            e.move_to(ellipse_point(a, b, tilt, start))

        eq_dirac_text = VGroup(
            Text("Dirac Equation"),
            MathTex(r"i \gamma^{\mu}\partial_{\mu}\psi=0"),
        ).arrange(DOWN)
        eq_dirac_text.move_to(4 * LEFT + 3 * UP)

        eq_schrodinger_text = VGroup(
            Text("Schrödinger Equation"),
            MathTex(r"i \hbar \frac{\partial}{\partial t}\psi -\hat{H}\psi=0"),
        ).arrange(DOWN)
        eq_schrodinger_text.move_to(4 * RIGHT + 2 * DOWN)

        self.play(
            Create(eq_dirac_text),
            Create(eq_schrodinger_text),
            *[FadeIn(e, scale=0.5) for e in [e1a, e1b, e2a, e2b, e3a, e3b]],
            run_time=0.5,
        )

        e1a.add_updater(orbit_updater(e1a, 0, 2 * PI / 4, 0))
        e1b.add_updater(orbit_updater(e1b, 0, 2 * PI / 4, PI))
        e2a.add_updater(orbit_updater(e2a, PI / 3, 2 * PI / 6, 0))
        e2b.add_updater(orbit_updater(e2b, PI / 3, 2 * PI / 6, PI))
        e3a.add_updater(orbit_updater(e3a, 2 * PI / 3, 2 * PI / 9, 0))
        e3b.add_updater(orbit_updater(e3b, 2 * PI / 3, 2 * PI / 9, PI))

        self.wait(5)

        # ════════════════════════════════════════════════════════════════════
        # SLIDE 2 — zoom into nucleus, show E field
        # ════════════════════════════════════════════════════════════════════
        self.play(
            Uncreate(e1a),
            Uncreate(e1b),
            Uncreate(e2a),
            Uncreate(e2b),
            Uncreate(e3a),
            Uncreate(e3b),
        )
        self.wait()
        self.slide_index += 1
        update_slide_indicator()
        self.next_slide()

        self.play(Uncreate(eq_schrodinger_text), Uncreate(eq_dirac_text))
        self.wait()
        self.next_slide()

        zoom_factor = 3
        self.play(
            nucleons.animate.scale(zoom_factor),
            orbit1.animate.scale(zoom_factor * 3),
            orbit2.animate.scale(zoom_factor * 3),
            orbit3.animate.scale(zoom_factor * 3),
            run_time=2.5,
            rate_func=smooth,
        )

        num_lines = 24
        field_lines = VGroup()
        for i in range(num_lines):
            angle = 2 * PI * i / num_lines
            start = 0.5 * np.array([np.cos(angle), np.sin(angle), 0])
            end = 0.6 * 6.0 * np.array([np.cos(angle), np.sin(angle), 0])
            line = Arrow(
                start,
                end,
                buff=0,
                stroke_width=1.5,
                color=YELLOW_E,
                tip_length=0.15,
                max_tip_length_to_length_ratio=0.15,
            )
            field_lines.add(line)

        glow_E = create_glow(nucleons, 0.6 * 5, RED_B)
        self.next_slide()

        self.play(
            LaggedStart(*[GrowArrow(line) for line in field_lines], lag_ratio=0.05),
            GrowFromCenter(glow_E),
            run_time=1.5,
        )
        self.wait(1)
        self.next_slide()

        # ════════════════════════════════════════════════════════════════════
        # SLIDE 3 — virtual pairs appear and orient
        # ════════════════════════════════════════════════════════════════════
        virtual_pairs = VGroup()
        vp_pos = [
            [2 * LEFT, 1 * UP],
            [2.5 * RIGHT, 0.3 * DOWN],
            [1.5 * RIGHT, 2 * UP],
            [4 * LEFT, 2.5 * DOWN],
            [1.5 * LEFT, 1.5 * DOWN],
            [2.5 * RIGHT, 2 * DOWN],
        ]
        vp_angles = []
        for i in range(len(vp_pos)):
            obj, angle = make_virtual_pair(vp_pos[i])
            vp_angles.append(angle)
            virtual_pairs.add(obj)

        leg_pos = legend_item(positron_color, "positron")
        new_legend = VGroup(leg_p, leg_n, leg_e, leg_pos)
        new_legend.arrange(RIGHT, buff=0.5)
        new_legend.to_edge(DOWN, buff=0.4)

        self.play(
            LaggedStart(
                *[
                    GrowFromPoint(virtual_pairs[i], vp_pos[i][0] + vp_pos[i][1])
                    for i in range(len(vp_pos))
                ],
                lag_ratio=0.1,
            ),
            Transform(legend, new_legend),
        )

        for i in range(len(virtual_pairs)):
            pos_x = vp_pos[i][0][0]
            pos_y = vp_pos[i][1][1]
            vp_angles[i] = -1 * vp_angles[i] + np.arctan2(pos_y, pos_x) + np.pi

        self.next_slide()

        self.play(
            *[Rotate(virtual_pairs[i], vp_angles[i]) for i in range(len(vp_angles))],
            *[
                line.animate.put_start_and_end_on(
                    line.get_start(),
                    line.get_start() + (line.get_end() - line.get_start()) * 1 / 0.6,
                )
                .set_color(RED_B)
                .set_opacity(1)
                for line in field_lines
            ],
            glow_E.animate.scale(1 / 0.6),
        )
        self.wait(1)
        self.next_slide()

        # ════════════════════════════════════════════════════════════════════
        # SLIDE 4 — electron enters
        # ════════════════════════════════════════════════════════════════════
        new_el = make_electron()
        new_el.move_to(10 * RIGHT + 3 * UP).set_z_index(2)

        self.next_slide()
        self.play(
            LaggedStart(
                FadeOut(glow_E, field_lines, virtual_pairs),
                new_el.animate.move_to(4.5 * RIGHT + 2.5 * UP),
            )
        )
        self.wait(0.5)
        self.next_slide()

        # ════════════════════════════════════════════════════════════════════
        # SLIDE 5 — photon exchange
        # ════════════════════════════════════════════════════════════════════
        nucleus_pos = nucleons.get_center()
        el_pos = new_el.get_center()

        for i in range(10):
            p_start, p_end = (
                (el_pos, nucleus_pos) if i % 2 == 0 else (nucleus_pos, el_pos)
            )
            photon = make_photon(p_start, p_end, n_waves=5, amplitude=0.12).set_z_index(
                0
            )
            self.play(Create(photon), run_time=0.5)
            self.play(Uncreate(photon), run_time=0.2)

        self.wait(0.5)
        self.next_slide()

        # ════════════════════════════════════════════════════════════════════
        # SLIDE 6 — vacuum polarization
        # ════════════════════════════════════════════════════════════════════
        photon = make_photon(el_pos, nucleus_pos - 0.4 * (nucleus_pos - el_pos))
        self.play(Create(photon), run_time=0.4)

        vpair, angle = make_virtual_pair([0.4 * 4.5 * RIGHT, 0.4 * 2.5 * UP])
        vpair.move_to(
            0.4 * (4.5 * RIGHT + 2.5 * UP) - el_pos / np.linalg.norm(el_pos) * 0.4
        )
        pos = vpair.get_center()
        vpair.rotate(-1 * angle + np.arctan2(pos[1], pos[0]) + np.pi)
        self.play(GrowFromPoint(vpair, 0.4 * (4.5 * RIGHT + 2.5 * UP)))
        self.wait(1)
        self.next_slide()

        # ════════════════════════════════════════════════════════════════════
        # SLIDE 7 — Feynman diagram
        # ════════════════════════════════════════════════════════════════════
        vp_diagram = VGroup(
            Line(5.5 * LEFT + 1 * UP, 3.5 * LEFT + 1 * UP),
            Line(5.5 * LEFT + 0.9 * UP, 3.5 * LEFT + 0.9 * UP),
            make_photon(4.5 * LEFT + 1 * UP, 4.5 * LEFT + 2 * UP, tail=0.1, n_waves=3),
            Circle(0.5, color=WHITE).move_to(4.5 * LEFT + 2.5 * UP),
            make_arrow_tip(5 * LEFT + 2.5 * UP, UP, WHITE),
            make_arrow_tip(4 * LEFT + 2.5 * UP, DOWN, WHITE),
        )
        title = Text("Vacuum Polarization", font_size=36).next_to(vp_diagram, DOWN)
        self.play(Create(vp_diagram), Create(title))
        self.wait()
        self.next_slide()

        self.play(FadeOut(vp_diagram, vpair, photon, new_el, title))
        self.wait()
        self.next_slide()

        # ════════════════════════════════════════════════════════════════════
        # SLIDE 8 — self-energy (photon meets electron at final point)
        # ════════════════════════════════════════════════════════════════════

        se_diagram = VGroup(
            Line(6 * LEFT + 1 * UP, 3 * LEFT + 1 * UP),
            Line(6 * LEFT + 0.9 * UP, 3 * LEFT + 0.9 * UP),
            # make_photon(5 * LEFT + 1 * UP, 4 * LEFT + 2 * UP, tail=0.1, n_waves=3),
            make_arc_photon(
                5.5 * LEFT + 1 * UP,
                3.5 * LEFT + 1 * UP,
                PI,
                n_waves=6,
                amplitude=0.15,
                add_arrow=False,
                tail=0.1,
                head=0.1,
            ),
        )
        title = Text("Self Energy", font_size=36).next_to(se_diagram, DOWN)

        se_electron = make_electron()

        a_se, b_se = 3.5, 2.0
        tilt_se = 0
        speed_se = 2 * PI / 4

        t_se = [0.0]

        a_tracker = ValueTracker(a_se)
        b_tracker = ValueTracker(b_se)

        def se_updater(mob, dt):
            t_se[0] += dt * speed_se
            mob.move_to(
                ellipse_point(
                    a_tracker.get_value(),
                    b_tracker.get_value(),
                    tilt_se,
                    t_se[0],
                )
            )

        se_orbit = always_redraw(
            lambda: Ellipse(
                width=2 * a_tracker.get_value(),
                height=2 * b_tracker.get_value(),
                color=GREY,
                stroke_opacity=0.4,
                stroke_width=1.2,
            )
        )

        se_electron.move_to(ellipse_point(a_se, b_se, tilt_se, t_se[0]))

        self.play(Create(se_orbit), FadeIn(se_electron, scale=0.5))
        se_electron.add_updater(se_updater)

        self.wait(3)
        self.next_slide()

        # ── snap emission point ──────────────────────────────────────────────
        se_electron.clear_updaters()

        snap_t = round(t_se[0] / (PI / 2)) * (PI / 2)
        emit_pos = ellipse_point(a_se, b_se, tilt_se, snap_t)

        self.play(se_electron.animate.move_to(emit_pos), run_time=0.3)
        t_se[0] = snap_t

        # ── define final orbit FIRST ─────────────────────────────────────────
        a_big, b_big = a_se * 1.35, b_se * 1.35
        absorb_t = snap_t + PI / 2

        # absorption point on FINAL orbit
        absorb_pos = ellipse_point(a_big, b_big, tilt_se, absorb_t)

        r_small = 0.07
        r_normal = 0.13

        # ── build photon ONCE using final geometry ───────────────────────────
        full_photon = make_arc_photon(
            emit_pos,
            absorb_pos,
            angle=PI * 0.7,
            n_waves=4,
            amplitude=0.1,
        )
        full_points = full_photon.get_all_points()

        photon_partial = VMobject(color=WHITE, stroke_width=2)
        self.add(photon_partial)

        progress = ValueTracker(0.0)

        def photon_updater(mob):
            frac = progress.get_value()

            if frac < 0.02:
                mob.set_points([])
                return

            k = int(frac * len(full_points))
            if k < 4:
                mob.set_points([])
                return

            mob.set_points_smoothly(full_points[:k])

        photon_partial.add_updater(photon_updater)

        # ── simultaneous evolution ───────────────────────────────────────────
        self.play(
            Create(title),
            Create(se_diagram),
            se_electron.animate.scale(r_small / r_normal),
        )
        self.play(
            progress.animate.set_value(1.0),
            a_tracker.animate.set_value(a_big),
            b_tracker.animate.set_value(b_big),
            UpdateFromFunc(
                se_electron,
                lambda mob: mob.move_to(
                    ellipse_point(
                        a_tracker.get_value(),
                        b_tracker.get_value(),
                        tilt_se,
                        snap_t + progress.get_value() * (absorb_t - snap_t),
                    )
                ),
            ),
            run_time=2.0,
            rate_func=smooth,
        )

        photon_partial.clear_updaters()

        # ── absorption (they meet EXACTLY here) ──────────────────────────────
        flash = Circle(radius=0.2, color=WHITE, fill_opacity=0.5).move_to(absorb_pos)

        self.play(
            FadeIn(flash),
            FadeOut(photon_partial),
            se_electron.animate.scale(r_normal / r_small),
            run_time=0.2,
        )
        self.play(FadeOut(flash), run_time=0.2)

        t_se[0] = absorb_t
        # ── snap electron onto restored orbit ────────────────────────────────
        final_pos = ellipse_point(a_se, b_se, tilt_se, absorb_t)

        # ── return orbit smoothly ────────────────────────────────────────────
        self.play(
            a_tracker.animate.set_value(a_se),
            b_tracker.animate.set_value(b_se),
            se_electron.animate.move_to(final_pos),
            run_time=0.8,
            rate_func=smooth,
        )

        t_se[0] = absorb_t

        # ── resume motion ────────────────────────────────────────────────────
        se_electron.add_updater(se_updater)
        self.wait(5)
        self.next_slide()
        self.play(
            *[FadeOut(mob) for mob in self.mobjects if mob is not self.slide_indicator],
            run_time=1.0,
        )

        self.next_slide()

        mixed_diagram1 = VGroup(
            Line(6 * LEFT + 1 * UP, 3 * LEFT + 1 * UP),
            Line(6 * LEFT + 0.9 * UP, 3 * LEFT + 0.9 * UP),
            # make_photon(5 * LEFT + 1 * UP, 4 * LEFT + 2 * UP, tail=0.1, n_waves=3),
            make_arc_photon(
                3.5 * LEFT + 0.95 * UP,
                5.5 * LEFT + 0.95 * UP,
                -PI,
                n_waves=6,
                amplitude=0.15,
                add_arrow=False,
                tail=0.1,
                head=0.1,
            ),
            make_photon(4.5 * LEFT + 1 * UP, 4.5 * LEFT + 2 * UP, tail=0.1, n_waves=3),
            Circle(0.5, color=WHITE).move_to(4.5 * LEFT + 2.5 * UP),
            make_arrow_tip(5 * LEFT + 2.5 * UP, UP, WHITE),
            make_arrow_tip(4 * LEFT + 2.5 * UP, DOWN, WHITE),
        )

        mixed_diagram2 = VGroup(
            Line(6 * LEFT + 1 * UP, 3 * LEFT + 1 * UP),
            Line(6 * LEFT + 0.9 * UP, 3 * LEFT + 0.9 * UP),
            # make_photon(5 * LEFT + 1 * UP, 4 * LEFT + 2 * UP, tail=0.1, n_waves=3),
            make_photon(4.5 * LEFT + 1 * UP, 4.5 * LEFT + 2 * UP, tail=0.1, n_waves=3),
            make_photon(
                5 * LEFT + 2.5 * UP,
                4 * LEFT + 2.5 * UP,
                n_waves=4,
                amplitude=0.1,
                tail=0.05,
            ),
            Circle(0.5, color=WHITE).move_to(4.5 * LEFT + 2.5 * UP),
            # make_arrow_tip(5 * LEFT + 2.5 * UP, UP, WHITE),
            # make_arrow_tip(4 * LEFT + 2.5 * UP, DOWN, WHITE),
        ).shift(4.5 * RIGHT)

        mixed_diagram2 = VGroup(
            Line(6 * LEFT + 1 * UP, 3 * LEFT + 1 * UP),
            Line(6 * LEFT + 0.9 * UP, 3 * LEFT + 0.9 * UP),
            # make_photon(5 * LEFT + 1 * UP, 4 * LEFT + 2 * UP, tail=0.1, n_waves=3),
            make_photon(4.5 * LEFT + 1 * UP, 4.5 * LEFT + 2 * UP, tail=0.1, n_waves=3),
            make_photon(
                5 * LEFT + 2.5 * UP,
                4 * LEFT + 2.5 * UP,
                n_waves=4,
                amplitude=0.1,
                tail=0.05,
            ),
            Circle(0.5, color=WHITE).move_to(4.5 * LEFT + 2.5 * UP),
            # make_arrow_tip(5 * LEFT + 2.5 * UP, UP, WHITE),
            # make_arrow_tip(4 * LEFT + 2.5 * UP, DOWN, WHITE),
        ).shift(4.5 * RIGHT, 3 * DOWN)

        mixed_diagram3 = VGroup(
            Line(6 * LEFT + 1 * UP, 3 * LEFT + 1 * UP),
            Line(6 * LEFT + 0.9 * UP, 3 * LEFT + 0.9 * UP),
            # make_photon(5 * LEFT + 1 * UP, 4 * LEFT + 2 * UP, tail=0.1, n_waves=3),
            make_arc_photon(
                5.5 * LEFT + 0.95 * UP,
                5 * LEFT + 2.5 * UP,
                PI / 2,
                n_waves=3,
                amplitude=0.15,
                add_arrow=False,
                tail=0.1,
                head=0.1,
            ),
            make_arc_photon(
                4 * LEFT + 2.5 * UP,
                3.5 * LEFT + 0.95 * UP,
                PI / 2,
                n_waves=3,
                amplitude=0.15,
                add_arrow=False,
                tail=0.1,
                head=0.1,
            ),
            # make_photon(4.5 * LEFT + 1 * UP, 4.5 * LEFT + 2 * UP, tail=0.1, n_waves=3),
            Circle(0.5, color=WHITE).move_to(4.5 * LEFT + 2.5 * UP),
            # make_arrow_tip(5 * LEFT + 2.5 * UP, UP, WHITE),
            # make_arrow_tip(4 * LEFT + 2.5 * UP, DOWN, WHITE),
        ).shift(9 * RIGHT)

        mixed_diagram_text = Paragraph("Mixed", "Diagrams", alignment="center").shift(
            2 * UP
        )

        self.play(
            FadeIn(mixed_diagram1),
            FadeIn(mixed_diagram2),
            FadeIn(mixed_diagram3),
            FadeIn(mixed_diagram_text),
        )

        self.wait()
        self.slide_index += 1
        update_slide_indicator()
        self.next_slide()


class HCI_Slide(Slide):

    random.seed(0)
    np.random.seed(0)

    def construct(self):
        ### Redefine play
        # _original_play = self.play

        # def play_and_wait(*args, **kwargs):
        #     _original_play(*args, **kwargs)
        #     self.wait()

        # self.play = play_and_wait
        ### Rest of slide

        self.slide_index = 3

        self.slide_indicator = Text(
            f"{self.slide_index}",
            font_size=28,
            color=GREY_B,
        ).to_corner(DR, buff=0.3)

        self.add(self.slide_indicator)

        def update_slide_indicator():
            new = Text(
                f"{self.slide_index}",
                font_size=28,
                color=GREY_B,
            ).to_corner(DR, buff=0.3)

            self.play(Transform(self.slide_indicator, new), run_time=0.2)

        def ellipse_point_tilted(a, b, tilt, tilt2, t):
            local_x = a * np.cos(t)
            local_y = b * np.sin(t)
            rx = local_x * np.cos(tilt) - local_y * np.sin(tilt)
            ry = local_x * np.sin(tilt) + local_y * np.cos(tilt)
            rx2 = rx * np.cos(tilt2) - ry * 0.3 * np.sin(tilt2)
            ry2 = rx * np.sin(tilt2) * 0.3 + ry * np.cos(tilt2)
            return np.array([rx2, ry2, 0])

        def random_in_sphere(radius):
            v = np.random.normal(size=3)
            v /= np.linalg.norm(v)
            v *= np.random.random() ** (1 / 3)
            return radius * v

        def generate_nucleus(A, Z, radius=1.2):
            positions = [random_in_sphere(radius) for _ in range(A)]
            np.random.shuffle(positions)
            types = np.array(["p"] * Z + ["n"] * (A - Z))
            np.random.shuffle(types)
            return positions, types

        # ── Uranium nucleus ─────────────────────────────────────────────
        Z = 92
        A = 238

        label = VGroup(
            Text("Uranium", font_size=32, color=WHITE),
            Text("92 electrons", font_size=22, color=GREY_B),
        ).arrange(DOWN, buff=0.15)

        box = SurroundingRectangle(
            label,
            buff=0.3,
            color=WHITE,
            stroke_width=0.8,
            stroke_opacity=0.5,
            fill_color=BLACK,
            fill_opacity=0.7,
        )

        label_group = VGroup(box, label).to_corner(UL, buff=0.4)
        label_group.set_z_index(10)

        self.add(label_group)

        positions, types = generate_nucleus(A, Z, radius=0.5)
        nucleons = VGroup()
        for pos, kind in zip(positions, types):
            color = proton_color if kind == "p" else neutron_color
            ball = Circle(radius=0.08, stroke_width=0)
            ball.set_fill(color, opacity=1)
            ball.move_to(pos)
            highlight = Circle(radius=0.03, stroke_width=0)
            highlight.set_fill(WHITE, opacity=0.25)
            highlight.move_to(pos + 0.02 * UP + 0.02 * LEFT)
            nucleons.add(ball, highlight)
        nucleons.scale(0.9).move_to(ORIGIN)

        # ── Electron shells for Uranium: 2,8,18,32,21,9,2 ──────────────
        shell_counts = [2, 8, 18, 32, 21, 9, 2]
        # base_radii scaled up by 2.5x from [0.8, 1.3, 1.9, 2.6, 3.3, 4.0, 4.6]
        base_radii = [2.0, 3.25, 4.75, 6.5, 8.25, 10.0, 11.5]
        b_ratio = 0.38
        speeds = [2.4, 1.8, 1.4, 1.0, 0.75, 0.55, 0.40]

        all_electrons = []
        all_orbits = []
        electron_params = []  # store (a, b, tilt, tilt2) per electron

        random.seed(42)
        np.random.seed(42)

        for shell_idx, (count, shell_a) in enumerate(zip(shell_counts, base_radii)):
            speed = speeds[shell_idx]

            for i in range(count):
                phase = 2 * PI * i / count

                tilt = random.uniform(0, PI)
                tilt2 = random.uniform(0, PI * 0.6)
                a = shell_a * random.uniform(0.88, 1.12)
                b = a * b_ratio * random.uniform(0.75, 1.25)

                electron_params.append((a, b, tilt, tilt2))

                e = make_electron(radius=0.05)
                e.move_to(ellipse_point_tilted(a, b, tilt, tilt2, phase))

                def make_updater(
                    a=a, b=b, tilt=tilt, tilt2=tilt2, phase=phase, speed=speed
                ):
                    state = {"t": phase}

                    def updater(mob, dt):
                        state["t"] += dt * speed
                        mob.move_to(ellipse_point_tilted(a, b, tilt, tilt2, state["t"]))

                    return updater

                e.add_updater(make_updater())
                all_electrons.append(e)

        electrons_group = VGroup(*all_electrons)

        # ── Animate ─────────────────────────────────────────────────────
        self.play(GrowFromCenter(nucleons), Create(label_group))
        self.play(Create(electrons_group))
        self.wait(30)
        self.next_slide()

        chosen_e = all_electrons.pop(20)
        chosen_a, chosen_b, chosen_tilt, chosen_tilt2 = electron_params[20]

        label2 = VGroup(
            Text("Hydrogen-like Uranium", font_size=32, color=WHITE),
            Text("1 electron", font_size=22, color=GREY_B),
        ).arrange(DOWN, buff=0.15)

        box2 = SurroundingRectangle(
            label2,
            buff=0.3,
            color=WHITE,
            stroke_width=0.8,
            stroke_opacity=0.5,
            fill_color=BLACK,
            fill_opacity=0.7,
        )
        label_group2 = VGroup(box2, label2).to_corner(UL, buff=0.4)
        label_group2.set_z_index(10)

        self.play(
            *[Uncreate(e) for e in all_electrons[:]],
            Transform(label_group, label_group2),
        )
        self.wait(30)
        self.next_slide()

        chosen_e.clear_updaters()

        a_tracker = ValueTracker(chosen_a)
        b_tracker = ValueTracker(chosen_b)
        t_val = [0.0]
        speed_val = [speeds[0]]

        def shrink_updater(mob, dt):
            # gradually speed up as orbit collapses (angular momentum hint)
            speed_val[0] += dt * 0.4
            t_val[0] += dt * speed_val[0]
            mob.move_to(
                ellipse_point_tilted(
                    a_tracker.get_value(),
                    b_tracker.get_value(),
                    chosen_tilt,
                    chosen_tilt2,
                    t_val[0],
                )
            )

        chosen_e.add_updater(shrink_updater)

        # collapse to a very tight orbit (HCI: nearly bare nucleus)
        self.play(
            a_tracker.animate.set_value(chosen_a * 0.3),
            b_tracker.animate.set_value(chosen_b * 0.3),
            chosen_e.animate.set_color(electron_color),
            run_time=2.5,
            rate_func=smooth,
        )

        self.wait(3.5)
        chosen_e.clear_updaters()

        self.wait(2)
        self.next_slide()

        # ── SLIDE 4 — zoom nucleus ────────────────────────────────────────
        atom = VGroup(nucleons, chosen_e)
        self.play(
            atom.animate.scale(2.5),
            run_time=3.0,
            rate_func=smooth,
        )

        self.wait()
        self.next_slide()

        label3 = Text("High electric field", color=GREEN_D).move_to(
            UP * 2 + 2.5 * RIGHT
        )

        self.play(Create(label3))
        self.wait()
        self.next_slide()

        pos = chosen_e.get_center()
        a = np.linalg.norm(pos)
        b = a * 0.6
        orbit1 = Ellipse(
            width=2 * a,
            height=2 * b,
            color=WHITE,
            stroke_opacity=0.6,
            stroke_width=1.0,
        ).rotate(np.arctan2(pos[1], pos[0]))

        self.play(Create(orbit1), run_time=0.8)

        ghost = nucleons.copy().set_opacity(0.1)
        self.add(ghost)

        orbit2 = (
            Ellipse(
                width=2 * a,
                height=2 * b,
                color=WHITE,
                stroke_opacity=0.6,
                stroke_width=1.0,
            )
            .rotate(np.arctan2(pos[1], pos[0]))
            .scale(0.8)
        )

        orbit1_dashed = DashedVMobject(orbit1, num_dashes=30, dashed_ratio=0.5)
        orbit1_dashed.set_stroke(opacity=0.35)

        label4 = Text(
            "Limiting uncertainties\ncoming from the nuclear size",
            color=RED_D,
            font_size=DEFAULT_FONT_SIZE * 0.5,
        ).move_to(DOWN * 2 + 2.5 * LEFT)

        self.play(
            FadeOut(orbit1),
            FadeIn(orbit1_dashed),
            nucleons.animate.scale(0.6),
            chosen_e.animate.move_to(chosen_e.get_center() * 0.8),
            Create(orbit2),
            Create(label4),
            run_time=2.5,
            rate_func=smooth,
        )
        self.wait()


if __name__ == "__main__":
    # manim -pql main.py DefaultTemplate
    # manim-slides present DefaultTemplate
    pass
