#!/usr/bin/env python3
"""ERPA angle explorer.

Drag the head and path arrows around a top-down rat. The five ERPA
orientation signals update as you go:

    head_to_chosen_cos        cos(theta_head)
    head_to_chosen_sin        sin(theta_head)
    path_to_chosen_cos        cos(theta_path)
    path_to_chosen_sin        sin(theta_path)
    head_path_alignment   cos(theta_head - theta_path)

A sixth row shows sin(theta_head - theta_path) for contrast. It is not an
ERPA signal.

Angles are measured from the reference, which points toward the chosen
option. Positive angles are counterclockwise in this figure. Check the
package convention before labeling a figure with a side.

Run as a desktop window:
    erpa-angle-explorer
    erpa-angle-explorer --head 45 --path 10
    python -m erpa.extras.angle_explorer --head 45 --path 10

Save one posture as an image, with no window:
    erpa-angle-explorer --head 0 --path 180 --save backing_away.png

In Jupyter, with ipympl installed:
    %matplotlib widget
    from erpa.extras.angle_explorer import AngleExplorer
    app = AngleExplorer(head=30, path=-15)

Keep a reference to the returned object. The widgets stop responding if it
is garbage collected.

Controls:
    Drag the blue handle to turn the head.
    Drag the orange handle to change the direction of movement.
    Left and right arrow keys turn the head. Up and down turn the path.
    Hold Shift for 15 degree steps.

Requires numpy and matplotlib.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

__version__ = "1.0.0"

HEAD = "#0072B2"
PATH = "#D55E00"
INK = "#1A1E23"
MUTED = "#5A6470"
RULE = "#DADFE5"
TINT = "#EAF2F8"
RAT_FILL = "#E7EAEE"
RAT_LINE = "#6B747E"

PRESETS = (
    ("On course", 0, 0),
    ("Head leads turn", 45, 10),
    ("Scanning", -80, 5),
    ("Backing away", 0, 180),
    ("Turned away", 170, -20),
)

ROWS = (
    ("head cos", "head_to_chosen_cos", HEAD),
    ("head sin", "head_to_chosen_sin", HEAD),
    ("path cos", "path_to_chosen_cos", PATH),
    ("path sin", "path_to_chosen_sin", PATH),
    ("head–path cos", "head_path_alignment", INK),
    ("head–path sin", "not an ERPA signal", MUTED),
)
ROW_Y = (6.0, 5.0, 4.0, 3.0, 2.0, 0.55)

GLYPH_SCALE = 0.012   # data units per glyph unit
HEAD_ARROW = 0.75     # head arrow length, from the nose
PATH_ARROW = 1.60     # path arrow length, from the centroid
PATH_HANDLE = 1.72
GRAB_PX = 18          # grab radius for handles, in pixels


def wrap_deg(d: float) -> float:
    """Wrap an angle into the range from -180 up to, but not including, 180 degrees.

    Parameters
    ----------
    d : float
        Angle, in degrees.

    Returns
    -------
    float
        The same direction, in degrees, wrapped to ``[-180, 180)``.

    Examples
    --------
    >>> from erpa.extras.angle_explorer import wrap_deg
    >>> wrap_deg(270.0), wrap_deg(-190.0), wrap_deg(180.0)
    (-90.0, 170.0, -180.0)
    """
    return (float(d) + 180.0) % 360.0 - 180.0


def signals(head_deg: float, path_deg: float) -> dict[str, float]:
    """Compute the five ERPA direction signals for a head angle and a path angle.

    Angles are measured from the reference that points toward the chosen
    option. The five signals are the cosine and sine of the head angle, the
    cosine and sine of the path angle, and ``head_path_alignment``, the
    cosine of their difference. A sixth entry, the sine of the difference,
    is shown for contrast. It is not an ERPA signal.

    Parameters
    ----------
    head_deg : float
        Head direction from the reference, in degrees.
    path_deg : float
        Movement direction from the reference, in degrees.

    Returns
    -------
    dict of str to float
        The six values, each from -1 to 1.

    Examples
    --------
    An animal backing away: the head faces the chosen side and the body
    moves straight away from it.

    >>> from erpa.extras.angle_explorer import signals
    >>> values = signals(head_deg=0.0, path_deg=180.0)
    >>> values["head_to_chosen_cos"], values["path_to_chosen_cos"], values["head_path_alignment"]
    (1.0, -1.0, -1.0)
    """
    h, p = np.deg2rad(head_deg), np.deg2rad(path_deg)
    return {
        "head_to_chosen_cos": float(np.cos(h)),
        "head_to_chosen_sin": float(np.sin(h)),
        "path_to_chosen_cos": float(np.cos(p)),
        "path_to_chosen_sin": float(np.sin(p)),
        "head_path_alignment": float(np.cos(h - p)),
        "not an ERPA signal": float(np.sin(h - p)),
    }


def body_pose(head_deg: float, path_deg: float) -> tuple[float, float]:
    """Return the body angle and neck turn used to draw the animal.

    The body points between the head and the path directions. The neck
    turns at most 45 degrees.

    Parameters
    ----------
    head_deg : float
        Head direction, in degrees.
    path_deg : float
        Movement direction, in degrees.

    Returns
    -------
    body : float
        Body direction, in degrees.
    neck : float
        Head direction minus body direction, in degrees.

    Examples
    --------
    >>> from erpa.extras.angle_explorer.erpa_angle_explorer import body_pose
    >>> body_pose(30.0, 30.0)
    (30.0, 0.0)
    >>> body, neck = body_pose(90.0, 0.0)
    >>> round(body, 1), round(neck, 1)
    (45.0, 45.0)
    """
    d = wrap_deg(head_deg - path_deg)
    body = head_deg - 45.0 * np.sin(np.deg2rad(d))
    return float(body), float(head_deg - body)


def unit(deg: float) -> np.ndarray:
    """Return the unit vector that points at an angle.

    Parameters
    ----------
    deg : float
        Direction, in degrees, counterclockwise from the x axis.

    Returns
    -------
    numpy.ndarray, shape (2,)
        The unit vector ``(cos, sin)``.

    Examples
    --------
    >>> from erpa.extras.angle_explorer.erpa_angle_explorer import unit
    >>> unit(90.0).round(3)
    array([0., 1.])
    """
    a = np.deg2rad(deg)
    return np.array([np.cos(a), np.sin(a)])


def fmt(v: float) -> str:
    """Format a signal value with an explicit sign and two decimals.

    Values smaller than 0.005 in size print as ``"0.00"``. Negative values
    use the typographic minus sign.

    Parameters
    ----------
    v : float
        The value.

    Returns
    -------
    str
        The formatted value.

    Examples
    --------
    >>> from erpa.extras.angle_explorer.erpa_angle_explorer import fmt
    >>> fmt(0.866), fmt(0.001)
    ('+0.87', '0.00')
    """
    if abs(v) < 0.005:
        return "0.00"
    return ("+" if v > 0 else "−") + f"{abs(v):.2f}"


def fdeg(d: float) -> str:
    """Format an angle as whole degrees with an explicit sign.

    Zero has no sign. Negative values use the typographic minus sign.

    Parameters
    ----------
    d : float
        Angle, in degrees.

    Returns
    -------
    str
        The formatted angle, with a degree mark.

    Examples
    --------
    >>> from erpa.extras.angle_explorer.erpa_angle_explorer import fdeg
    >>> fdeg(44.6), fdeg(0.2)
    ('+45°', '0°')
    """
    d = int(round(d))
    return ("+" if d > 0 else ("−" if d < 0 else "")) + f"{abs(d)}°"


class AngleExplorer:
    """Interactive figure that shows how head and path angles become ERPA signals.

    Drag the blue handle to turn the head and the orange handle to change
    the direction of movement. The five direction signals update as you go.
    Arrow keys turn the head and the path. Hold Shift for 15-degree steps.
    In Jupyter, use ``%matplotlib widget`` and keep the returned object in a
    variable, or the controls stop responding.

    Parameters
    ----------
    head : float, optional
        Starting head angle from the reference, in degrees. Default is 30.0.
    path : float, optional
        Starting path angle from the reference, in degrees. Default is
        -15.0.
    figsize : tuple of float, optional
        Figure size, in inches. Default is ``(12.0, 6.6)``.

    Attributes
    ----------
    head : float
        Current head angle, in degrees, wrapped to ``[-180, 180)``.
    path : float
        Current path angle, in degrees, wrapped to ``[-180, 180)``.
    values : dict of str to float
        Current signal values, as from ``signals``.
    fig : matplotlib.figure.Figure
        The figure.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from erpa.extras.angle_explorer import AngleExplorer
    >>> app = AngleExplorer(head=30.0, path=-15.0)
    >>> app.head, app.path
    (30.0, -15.0)
    >>> round(app.values["head_path_alignment"], 3)       # cos(45 degrees)
    0.707
    >>> plt.close(app.fig)
    """

    def __init__(self, head: float = 30.0, path: float = -15.0, figsize=(12.0, 6.6)):
        import matplotlib.pyplot as plt
        from matplotlib import patheffects
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, PathPatch
        from matplotlib.path import Path
        from matplotlib.widgets import Button, Slider

        for key, names in (("keymap.back", ("left",)), ("keymap.forward", ("right",))):
            plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in names]

        self._active = None
        fig = plt.figure(figsize=figsize, facecolor="white")
        self.fig = fig
        fig.text(0.02, 0.955, "ERPA angle explorer", fontsize=15, weight="bold", color=INK)
        fig.text(0.02, 0.918,
                 "Drag the blue handle to turn the head and the orange handle to change the direction of movement. "
                 "Keys: ←/→ head, ↑/↓ path, Shift for 15° steps.",
                 fontsize=9.5, color=MUTED)

        # scene
        ax = fig.add_axes([0.02, 0.17, 0.46, 0.72])
        self.ax = ax
        ax.set_xlim(-2.0, 2.35)
        ax.set_ylim(-2.0, 2.0)
        ax.set_aspect("equal")
        ax.set_facecolor(TINT)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(RULE)
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(PATH_HANDLE * np.cos(t), PATH_HANDLE * np.sin(t), ls=(0, (1, 4)), lw=1, color=RULE, zorder=1)
        ax.plot([0, 2.1], [0, 0], ls=(0, (6, 5)), lw=1.6, color=MUTED, zorder=2)
        ax.plot([2.17], [0], "o", ms=11, mfc="white", mec=INK, mew=2.5, zorder=3)
        ax.text(2.2, 0.13, "toward chosen", ha="right", va="bottom", fontsize=9.5, color=MUTED)

        # rat glyph, in glyph units facing +x
        C, M, L = Path.CURVE4, Path.MOVETO, Path.LINETO
        tail = Path([(-30, 0), (-46, -3), (-58, -13), (-76, -7)], [M, C, C, C])
        head_shape = Path([(-3, 9), (9, 10), (19, 5), (26, 0), (19, -5), (9, -10), (-3, -9), (-3, 9)],
                          [M, C, C, C, C, C, C, Path.CLOSEPOLY])
        kw = dict(facecolor=RAT_FILL, edgecolor=RAT_LINE, lw=1.3, zorder=4)
        self._body_parts = [
            PathPatch(tail, facecolor="none", edgecolor=RAT_LINE, lw=1.8, capstyle="round", zorder=4),
            Ellipse((-4, 0), 56, 29, **kw),
        ]
        self._neck_parts = [
            Circle((3, 9.5), 5, **kw), Circle((3, -9.5), 5, **kw),
            PathPatch(head_shape, **kw),
            Circle((26, 0), 2, facecolor=RAT_LINE, edgecolor="none", zorder=4),
        ]
        for p in self._body_parts + self._neck_parts:
            ax.add_patch(p)

        halo = [patheffects.withStroke(linewidth=7, foreground="white")]
        self._arc_head = Line2D([], [], color=HEAD, lw=1.6, zorder=3)
        self._arc_path = Line2D([], [], color=PATH, lw=1.6, zorder=3)
        ax.add_line(self._arc_head)
        ax.add_line(self._arc_path)
        self._path_arrow = FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=20, lw=3,
                                           color=PATH, shrinkA=0, shrinkB=0, zorder=6, path_effects=halo)
        self._head_arrow = FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=20, lw=3,
                                           color=HEAD, shrinkA=0, shrinkB=0, zorder=7)
        ax.add_patch(self._path_arrow)
        ax.add_patch(self._head_arrow)
        (self._h_handle,) = ax.plot([], [], "o", ms=15, mfc=HEAD, mec="white", mew=2.5, zorder=10)
        (self._p_handle,) = ax.plot([], [], "o", ms=15, mfc=PATH, mec="white", mew=2.5, zorder=10)

        # sliders
        s_head = fig.add_axes([0.09, 0.095, 0.33, 0.03])
        s_path = fig.add_axes([0.09, 0.045, 0.33, 0.03])
        self.head_slider = Slider(s_head, "head θ", -180, 180, valinit=wrap_deg(head), valstep=1,
                                  color=HEAD, initcolor="none")
        self.path_slider = Slider(s_path, "path θ", -180, 180, valinit=wrap_deg(path), valstep=1,
                                  color=PATH, initcolor="none")
        for sl in (self.head_slider, self.path_slider):
            sl.valtext.set_fontfamily("monospace")
            sl.on_changed(lambda _v: self._refresh())

        # readout bars
        bx = fig.add_axes([0.66, 0.30, 0.25, 0.52])
        self.bars_ax = bx
        bx.set_xlim(-1.05, 1.05)
        bx.set_ylim(0.0, 6.6)
        bx.set_yticks([])
        bx.set_xticks([-1, 0, 1], labels=["−1", "0", "+1"])
        bx.tick_params(axis="x", colors=MUTED, labelsize=9, length=3)
        for name in ("top", "right", "left"):
            bx.spines[name].set_visible(False)
        bx.spines["bottom"].set_color(RULE)
        bx.axhline(1.25, ls=(0, (3, 3)), lw=1, color=RULE)
        bx.axvline(0, color=MUTED, lw=1.2, zorder=3)
        self._bars, self._vals = [], []
        for (label, code, color), y in zip(ROWS, ROW_Y):
            ghost = code == "not an ERPA signal"
            bx.barh(y, 2.0, left=-1.0, height=0.5, color="#F2F4F6", edgecolor=RULE, lw=0.8, zorder=1)
            bar = bx.barh(y, 0.0, left=0.0, height=0.36, color=color, alpha=0.55 if ghost else 1.0, zorder=2)[0]
            self._bars.append(bar)
            bx.text(-1.12, y + 0.04, label, ha="right", va="bottom", fontsize=11, clip_on=False,
                    color=MUTED if ghost else INK, weight="normal" if ghost else "bold")
            bx.text(-1.12, y - 0.02, code, ha="right", va="top", fontsize=8, family="monospace",
                    color=MUTED, clip_on=False)
            self._vals.append(bx.text(1.12, y, "", ha="left", va="center", fontsize=11, family="monospace",
                                      color=INK, clip_on=False))
        self._angles = fig.text(0.535, 0.86, "", fontsize=11.5, color=INK)

        # presets
        self._buttons = []
        spots = [(0.55, 0.135), (0.695, 0.135), (0.84, 0.135), (0.55, 0.06), (0.695, 0.06)]
        for (label, h, p), (x, y) in zip(PRESETS, spots):
            bax = fig.add_axes([x, y, 0.135, 0.055])
            btn = Button(bax, label, color="white", hovercolor=TINT)
            btn.label.set_fontsize(10)
            for s in bax.spines.values():
                s.set_color(RULE)
            btn.on_clicked(lambda _e, h=h, p=p: self.set_angles(h, p))
            self._buttons.append(btn)
        fig.text(0.55, 0.205, "Example postures", fontsize=10, color=MUTED)

        fig.canvas.mpl_connect("button_press_event", self._on_press)
        fig.canvas.mpl_connect("motion_notify_event", self._on_move)
        fig.canvas.mpl_connect("button_release_event", self._on_release)
        fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._refresh()

    # public API -----------------------------------------------------------
    @property
    def head(self) -> float:
        """Current head angle, in degrees, wrapped to ``[-180, 180)``."""
        return wrap_deg(self.head_slider.val)

    @property
    def path(self) -> float:
        """Current path angle, in degrees, wrapped to ``[-180, 180)``."""
        return wrap_deg(self.path_slider.val)

    @property
    def values(self) -> dict[str, float]:
        """Current signal values, as from ``signals``."""
        return signals(self.head, self.path)

    def set_angles(self, head: float, path: float) -> None:
        """Set both angles and redraw the figure once.

        Parameters
        ----------
        head : float
            Head angle from the reference, in degrees.
        path : float
            Path angle from the reference, in degrees.

        Returns
        -------
        None

        Examples
        --------
        >>> import matplotlib.pyplot as plt
        >>> from erpa.extras.angle_explorer import AngleExplorer
        >>> app = AngleExplorer()
        >>> app.set_angles(head=0.0, path=180.0)               # backing away
        >>> app.head, app.path, app.values["head_path_alignment"]
        (0.0, -180.0, -1.0)
        >>> plt.close(app.fig)
        """
        self.path_slider.eventson = False
        self.path_slider.set_val(wrap_deg(path))
        self.path_slider.eventson = True
        self.head_slider.set_val(wrap_deg(head))

    def save(self, filename: str, dpi: int = 150) -> None:
        """Save the figure to a file.

        The file ending sets the format. SVG files keep text as editable text.

        Parameters
        ----------
        filename : str or path
            Output file, such as ``posture.png``, ``posture.svg``, or
            ``posture.pdf``.
        dpi : int, optional
            Resolution, in dots per inch. Default is 150.

        Returns
        -------
        None

        Examples
        --------
        >>> import pathlib, tempfile
        >>> import matplotlib.pyplot as plt
        >>> from erpa.extras.angle_explorer import AngleExplorer
        >>> path = pathlib.Path(tempfile.mkdtemp()) / "posture.png"
        >>> app = AngleExplorer(head=45.0, path=10.0)
        >>> app.save(path, dpi=72)
        >>> path.exists()
        True
        >>> plt.close(app.fig)
        """
        import matplotlib as mpl
        with mpl.rc_context({"svg.fonttype": "none"}):
            self.fig.savefig(filename, dpi=dpi, facecolor="white")

    # drawing --------------------------------------------------------------
    def _refresh(self) -> None:
        from matplotlib.transforms import Affine2D

        h, p = self.head, self.path
        body, neck = body_pose(h, p)
        s = GLYPH_SCALE
        body_tf = Affine2D().scale(s).rotate_deg(body) + self.ax.transData
        neck_tf = Affine2D().rotate_deg(neck).translate(18, 0).scale(s).rotate_deg(body) + self.ax.transData
        for part in self._body_parts:
            part.set_transform(body_tf)
        for part in self._neck_parts:
            part.set_transform(neck_tf)

        nose = s * (18 * unit(body) + 26 * unit(h))
        tip_h = nose + HEAD_ARROW * unit(h)
        self._head_arrow.set_positions(tuple(nose), tuple(tip_h))
        self._path_arrow.set_positions((0.0, 0.0), tuple(PATH_ARROW * unit(p)))
        hh = nose + (HEAD_ARROW + 0.09) * unit(h)
        ph = PATH_HANDLE * unit(p)
        self._h_handle.set_data([hh[0]], [hh[1]])
        self._p_handle.set_data([ph[0]], [ph[1]])
        for line, r, a in ((self._arc_head, 0.42, h), (self._arc_path, 0.58, p)):
            t = np.deg2rad(np.linspace(0.0, a, 60))
            line.set_data(r * np.cos(t), r * np.sin(t))

        vals = list(signals(h, p).values())
        for bar, txt, v in zip(self._bars, self._vals, vals):
            bar.set_width(v)
            txt.set_text(fmt(v))
        d = wrap_deg(h - p)
        self._angles.set_text(rf"$\theta_{{\mathrm{{head}}}}$ = {fdeg(h)}      "
                              rf"$\theta_{{\mathrm{{path}}}}$ = {fdeg(p)}      difference = {fdeg(d)}")
        self.fig.canvas.draw_idle()

    # events ---------------------------------------------------------------
    def _handle_hit(self, event):
        for name, handle in (("head", self._h_handle), ("path", self._p_handle)):
            x, y = handle.get_data()
            px, py = self.ax.transData.transform((x[0], y[0]))
            if np.hypot(event.x - px, event.y - py) <= GRAB_PX:
                return name
        return None

    def _on_press(self, event):
        if event.inaxes is self.ax and event.button == 1:
            self._active = self._handle_hit(event)

    def _on_move(self, event):
        if self._active is None or event.x is None:
            return
        x, y = self.ax.transData.inverted().transform((event.x, event.y))
        if np.hypot(x, y) < 0.05:
            return
        angle = round(float(np.degrees(np.arctan2(y, x))))
        slider = self.head_slider if self._active == "head" else self.path_slider
        slider.set_val(wrap_deg(angle))

    def _on_release(self, _event):
        self._active = None

    def _on_key(self, event):
        key = event.key or ""
        step = 15 if key.startswith("shift+") else 5
        key = key.replace("shift+", "")
        moves = {"left": (self.head_slider, step), "right": (self.head_slider, -step),
                 "up": (self.path_slider, step), "down": (self.path_slider, -step)}
        if key in moves:
            slider, delta = moves[key]
            slider.set_val(wrap_deg(slider.val + delta))


def main(argv=None) -> int:
    """Run the angle explorer from the command line.

    This runs the ``erpa-angle-explorer`` command. ``--head`` and ``--path``
    set the starting angles, in degrees. With ``--save FILE`` the figure is
    written and the signal values are printed, with no window. Otherwise
    the interactive window opens.

    Parameters
    ----------
    argv : list of str or None, optional
        Command-line arguments. None reads them from the command line.

    Returns
    -------
    int
        0 when the command succeeds.

    Examples
    --------
    Save one posture without opening a window.

    >>> import pathlib, tempfile
    >>> from erpa.extras.angle_explorer import main
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "backing_away.png"
    >>> main(["--head", "0", "--path", "180", "--save", str(path), "--dpi", "72"])  # doctest: +ELLIPSIS
    saved ...backing_away.png
      head_to_chosen_cos         +1.00
      head_to_chosen_sin         0.00
      path_to_chosen_cos         −1.00
      path_to_chosen_sin         0.00
      head_path_alignment        −1.00
      not an ERPA signal         0.00
    0
    """
    ap = argparse.ArgumentParser(description="Explore the ERPA head and path angle signals.")
    ap.add_argument("--head", type=float, default=30.0, help="head angle from the reference, degrees")
    ap.add_argument("--path", type=float, default=-15.0, help="path angle from the reference, degrees")
    ap.add_argument("--save", metavar="FILE", help="save the figure (png, svg or pdf) and exit")
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args(argv)

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    app = AngleExplorer(head=args.head, path=args.path)
    if args.save:
        app.save(args.save, dpi=args.dpi)
        print(f"saved {args.save}")
        for k, v in app.values.items():
            print(f"  {k:26s} {fmt(v)}")
        return 0
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
