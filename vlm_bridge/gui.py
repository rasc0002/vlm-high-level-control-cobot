"""
File: gui.py
Author: Raphael Schmidt
Date: 2024-03-25
─────────────────────────────
PipelineGUI class — all tkinter widgets and event handlers.

Layout (fullscreen, 3 columns):
┌───────────────────────────────────────────────────────────────┐
│  VLM Cobot Pipeline                             ─  ⛶  ✕      │
├──────────────────┬─────────────────────┬──────────────────────┤
│  STATE           │  VLM Chat           │  Camera View         │
│  Ready           │                     │                      │
│  ────────────── │  > sort by color    ├──────────────────────┤
│  STATUS          │    3 tasks found    │  Tasks               │
│  ● ROS2          │                     ├──────────────────────┤
│  ● VLM Server    │  ┌─────────────┐   │  Log                 │
│  ● Camera        │  │[cmd input]  │   │                      │
│  ────────────── │  │[Execute]    │   │                      │
│  CONTAINERS      │  └─────────────┘   │                      │
│  ...             │  (floats, centered) │                      │
└──────────────────┴─────────────────────┴──────────────────────┘

Slot buttons per container (2×2 grid):
Green = empty, Red = occupied. Click to toggle manually.
Slot layout: [1][2]  (1=base, 2=+X, 3=-Y, 4=+X-Y)
             [3][4]

Public API (called from pipeline.py):
  set_state(text, color)       — update state label
  set_busy(busy)               — lock/unlock execute button
  log(message)                 — append to log panel
  chat_user/vlm/sys(text)      — append to chat panel
  show_tasks(valid, rejected)  — populate tasks panel
  update_image(bgr_ndarray)    — show image in camera panel
  get_container_map()          — {marker_id: color_str}
  get_slot_states()            — {marker_id: [bool×4]}
  set_slot(id, slot_idx, bool) — mark slot occupied/empty
  reset_slots()                — clear all slots
  get_filter_modes()           — {bg_depth: bool, bg_color: bool}
  get_container_size()         — "small" | "large"

Dependencies:
  pip install pillow
"""

from __future__ import annotations

import logging
import os
import threading
import traceback
from collections.abc import Callable
from datetime import datetime

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

from dataset_camera import DatasetCamera

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Theme definitions
# ──────────────────────────────────────────────────────────────────────────────

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "BG_ROOT":    "#0a0a0a",
        "BG_HEADER":  "#0f0f0f",
        "BG_PANEL":   "#141414",
        "BG_CARD":    "#1c1c1c",
        "BG_INPUT":   "#242424",
        "BG_HOVER":   "#2a2a2a",
        "FG_PRIMARY": "#e2e2e2",
        "FG_MUTED":   "#7a7a7a",
        "FG_DIM":     "#444444",
        "ACCENT":     "#00c8f0",
        "TITLE_COLOR":"#0099b8",
        "ACCENT_GRY": "#2e2e2e",
        "BORDER":     "#2a2a2a",
        "BORDER_ACC": "#3a3a3a",
    },
    "light": {
        "BG_ROOT":    "#f0f0f0",
        "BG_HEADER":  "#ffffff",
        "BG_PANEL":   "#e8e8e8",
        "BG_CARD":    "#ffffff",
        "BG_INPUT":   "#d8d8d8",
        "BG_HOVER":   "#cccccc",
        "FG_PRIMARY": "#1a1a1a",
        "FG_MUTED":   "#555555",
        "FG_DIM":     "#aaaaaa",
        "ACCENT":     "#0099b8",
        "TITLE_COLOR":"#007a94",
        "ACCENT_GRY": "#cccccc",
        "BORDER":     "#c0c0c0",
        "BORDER_ACC": "#aaaaaa",
    },
}

# Chat-command strings that trigger a theme switch instead of the VLM pipeline.
THEME_COMMANDS: dict[str, str] = {
    "white mode": "light",
    "dark mode":  "dark",
}

# ──────────────────────────────────────────────────────────────────────────────
# Theme colours (active values — mutated by _switch_theme)
# ──────────────────────────────────────────────────────────────────────────────

BG_ROOT = "#0a0a0a"
BG_HEADER = "#0f0f0f"
BG_PANEL = "#141414"
BG_CARD = "#1c1c1c"
BG_INPUT = "#242424"
BG_HOVER = "#2a2a2a"
FG_PRIMARY = "#e2e2e2"
FG_MUTED = "#7a7a7a"
FG_DIM = "#444444"
ACCENT = "#00c8f0"
TITLE_COLOR = "#0099b8"
ACCENT_GRN = "#3ddc84"
ACCENT_RED = "#ff5252"
ACCENT_YEL = "#ffb830"
ACCENT_GRY = "#2e2e2e"
BORDER = "#2a2a2a"
BORDER_ACC = "#3a3a3a"
DOT_ON = ACCENT_GRN
DOT_OFF = ACCENT_RED
DOT_WARN = ACCENT_YEL


# ──────────────────────────────────────────────────────────────────────────────
# Fonts
# ──────────────────────────────────────────────────────────────────────────────

def _mono(size: int, bold: bool = False) -> tuple[str, int, str]:
    """Return a monospace font tuple for tkinter.

    Falls back to the first available font in the preference list.

    :param size: Font size in points.
    :type size: int
    :param bold: Whether to use bold weight.
    :type bold: bool
    :returns: (family, size, weight) tuple accepted by tkinter font arguments.
    :rtype: tuple[str, int, str]
    """
    weight = "bold" if bold else "normal"
    for fam in ("JetBrains Mono", "Consolas", "Courier New", "monospace"):
        return (fam, size, weight)


FONT_TITLE = _mono(20, bold=True)
FONT_BODY = _mono(16)
FONT_SMALL = _mono(15)
FONT_TINY = _mono(13)


# ──────────────────────────────────────────────────────────────────────────────
# Container / colour constants
# ──────────────────────────────────────────────────────────────────────────────

CONTAINER_IDS: list[int] = [30, 31, 32]
CONTAINER_COLORS: list[str] = ["red", "blue", "green", "unassigned"]
COLOR_SWATCHES: dict[str, str] = {
    "red": "#ff5252",
    "blue": "#448aff",
    "green": "#3ddc84",
    "unassigned": "#7a7a7a",
}


# ──────────────────────────────────────────────────────────────────────────────
# Reusable widget helpers
# ──────────────────────────────────────────────────────────────────────────────

import tkinter as tk


def _separator(parent, **kw) -> tk.Frame:
    """Create a 1px horizontal separator frame."""
    kw.setdefault("bg", BORDER)
    return tk.Frame(parent, height=1, **kw)


def _section_label(parent, text: str, bg: str = BG_PANEL) -> tk.Label:
    """Create a small uppercase section heading label."""
    return tk.Label(
        parent, text=text.upper(), font=FONT_TINY,
        fg=FG_DIM, bg=bg, anchor="w", padx=0, pady=4,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Custom widgets
# ──────────────────────────────────────────────────────────────────────────────

class RoundedFrame(tk.Canvas):
    """A Canvas that draws a rounded-rectangle border around an inner Frame."""

    def __init__(
        self,
        parent,
        radius: int = 10,
        bg_inner: str = BG_CARD,
        border_color: str = BORDER,
        border_width: int = 1,
        **kw,
    ) -> None:
        try:
            parent_bg = parent.cget("bg")
        except Exception:
            parent_bg = BG_PANEL
        canvas_bg = kw.pop("bg", parent_bg)
        super().__init__(parent, bg=canvas_bg, highlightthickness=0, **kw)
        self._r = radius
        self._bg_in = bg_inner
        self._border = border_color
        self._border_width = border_width
        self.inner = tk.Frame(self, bg=bg_inner)
        self._win = self.create_window(0, 0, anchor="nw", window=self.inner)
        self.bind("<Configure>", self._redraw)

    def _redraw(self, _=None) -> None:
        """Redraw the rounded rectangle to match the current widget size."""
        w, h = self.winfo_width(), self.winfo_height()
        if w < 4 or h < 4:
            return
        self.delete("rr")
        bw = self._border_width
        r = min(self._r, w // 2, h // 2)
        pts = [r, 0, w-r, 0, w, 0, w, r, w, h-r, w, h, w-r, h, r, h, 0, h, 0, h-r, 0, r, 0, 0]
        self.create_polygon(pts, smooth=True, fill=self._border, outline="", tags="rr")
        iw, ih = w - bw * 2, h - bw * 2
        ir = max(2, r - bw)
        if iw > 4 and ih > 4:
            ipts = [
                bw+ir, bw, bw+iw-ir, bw, bw+iw, bw, bw+iw, bw+ir,
                bw+iw, bw+ih-ir, bw+iw, bw+ih, bw+iw-ir, bw+ih,
                bw+ir, bw+ih, bw, bw+ih, bw, bw+ih-ir, bw, bw+ir, bw, bw,
            ]
            self.create_polygon(ipts, smooth=True, fill=self._bg_in, outline="", tags="rr")
        self.coords(self._win, bw, bw)
        self.itemconfig(self._win, width=max(1, iw), height=max(1, ih))


class RoundedButton(tk.Canvas):
    """A Canvas-based button with a rounded-rectangle background."""

    def __init__(
        self,
        parent,
        text: str,
        command: Callable[[], None] | None = None,
        radius: int = 16,
        bg: str = ACCENT,
        fg: str = BG_ROOT,
        bg_hover: str = "#00a8cc",
        font=None,
        padx: int = 22,
        pady: int = 10,
        **kw,
    ) -> None:
        try:
            parent_bg = parent.cget("bg")
        except Exception:
            parent_bg = BG_INPUT
        super().__init__(parent, bg=parent_bg, highlightthickness=0, cursor="hand2", **kw)
        self._text = text
        self._command = command
        self._command_enabled = True
        self._radius = radius
        self._bg = bg
        self._fg = fg
        self._bg_hover = bg_hover
        self._font = font or _mono(13, bold=True)
        tmp = tk.Label(font=self._font, text=text)
        tw = tmp.winfo_reqwidth()
        th = tmp.winfo_reqheight()
        self.configure(width=tw + padx * 2, height=th + pady * 2)
        self._draw(self._bg)
        self.bind("<Enter>", lambda _: self._on_hover(True))
        self.bind("<Leave>", lambda _: self._on_hover(False))
        self.bind("<Button-1>", lambda _: self._on_click())
        self.bind("<Configure>", lambda _: self._draw(self._bg))

    def _draw(self, fill: str) -> None:
        """Redraw the button with the given fill colour."""
        self.delete("all")
        w = self.winfo_width() or int(self["width"])
        h = self.winfo_height() or int(self["height"])
        r = min(self._radius, w // 2, h // 2)
        pts = [r, 0, w-r, 0, w, 0, w, r, w, h-r, w, h, w-r, h, r, h, 0, h, 0, h-r, 0, r, 0, 0]
        self.create_polygon(pts, smooth=True, fill=fill, outline="", tags="btn")
        self.create_text(w // 2, h // 2, text=self._text, fill=self._fg,
                         font=self._font, tags="lbl")

    def _on_hover(self, hovering: bool) -> None:
        """Switch background colour on hover if the button is enabled."""
        if self._command_enabled:
            self._draw(self._bg_hover if hovering else self._bg)

    def _on_click(self) -> None:
        """Fire the command callback on click if the button is enabled."""
        if not self._command_enabled:
            return
        self._draw(self._bg)
        if self._command:
            self.after(80, self._command)

    def set_state(self, enabled: bool) -> None:
        """Enable or disable the button, updating its visual appearance.

        :param enabled: True to enable, False to disable.
        :type enabled: bool
        """
        self._command_enabled = enabled
        self._draw(self._bg if enabled else FG_DIM)


# ──────────────────────────────────────────────────────────────────────────────
# Main GUI class
# ──────────────────────────────────────────────────────────────────────────────

class PipelineGUI:
    """Full-screen tkinter GUI for the VLM cobot pipeline.

    Parameters
    ----------
    root : tk.Tk
        The root tkinter window.
    on_execute : Callable | None
        Called with (command: str, container_map: dict) when Execute is pressed.
    status_poll_fn : Callable | None
        Called every 2 s with no arguments; must return
        {"ros": bool, "vlm": bool, "cam": bool}.
    on_close : Callable | None
        Called when the window close button is pressed, before destroying.
    no_camera : bool
        If True, automatically loads the most recent dataset session on startup.
    """

    def __init__(
        self,
        root: tk.Tk,
        on_execute: Callable[..., None] | None = None,
        status_poll_fn: Callable[[], dict[str, bool]] | None = None,
        on_close: Callable[[], None] | None = None,
        no_camera: bool = False,
    ) -> None:
        self.root = root
        self._on_execute_fn = on_execute
        self._status_poll = status_poll_fn
        self._on_close_fn = on_close
        self._no_camera = no_camera
        self._busy = False
        self._photo = None
        self._last_bgr = None
        self._current_theme: str = "dark"
        self._container_vars: dict[int, tk.StringVar] = {}
        self._slot_states: dict[int, list[bool]] = {mid: [False] * 4 for mid in CONTAINER_IDS}
        self._slot_buttons: dict[int, list] = {}
        self._mode_var = tk.StringVar(value="normal")
        self._skip_validation = tk.BooleanVar(value=False)
        self._validation_btns: dict[str, RoundedButton] = {}
        self._two_stage_inspection = tk.BooleanVar(value=False)
        self._inspection_btns: dict[str, RoundedButton] = {}
        self._filter_bg_depth = tk.BooleanVar(value=False)
        self._filter_bg_color = tk.BooleanVar(value=False)
        self._filter_btns: dict[str, RoundedButton] = {}
        self._container_size_var: tk.StringVar = tk.StringVar(value="large")
        self._container_size_btns: dict[str, RoundedButton] = {}
        self._dataset_camera: DatasetCamera | None = None
        self._loading_dataset: bool = False
        self._build_window()
        self._build_header()
        self._build_body()
        self._poll_status()

    # ── Window ────────────────────────────────────────────────────────────────

    def _build_window(self) -> None:
        """Configure the root window (fullscreen, keybindings, close handler)."""
        self.root.title("VLM Cobot Pipeline")
        self.root.configure(bg=BG_ROOT)
        self.root.attributes("-fullscreen", True)
        self.root.resizable(True, True)
        self.root.rowconfigure(1, weight=1)
        self.root.columnconfigure(0, weight=1)
        self.root.bind("<Escape>", lambda _: self.root.attributes("-fullscreen", False))
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _close(self) -> None:
        """Invoke the close callback, destroy the window, and exit the process."""
        if self._on_close_fn is not None:
            try:
                self._on_close_fn()
            except Exception:
                pass
        self.root.destroy()
        os._exit(0)

    # ── Header ────────────────────────────────────────────────────────────────

    def _build_header(self) -> None:
        """Build the top header bar with title and window control buttons."""
        hdr = tk.Frame(self.root, bg=BG_HEADER, pady=0)
        hdr.grid(row=0, column=0, sticky="ew")
        hdr.columnconfigure(0, weight=1)
        hdr.columnconfigure(1, weight=0)
        hdr.rowconfigure(0, weight=1)
        tk.Label(
            hdr, text="VLM Cobot Pipeline", font=FONT_TITLE,
            fg=TITLE_COLOR, bg=BG_HEADER,
        ).grid(row=0, column=0)
        btn_frame = tk.Frame(hdr, bg=BG_HEADER)
        btn_frame.grid(row=0, column=1, sticky="nse")
        btn_frame.rowconfigure(0, weight=1)
        wm_min = self._make_wm_btn(btn_frame, "─", FG_MUTED, ACCENT_GRY,
                                    lambda: self.root.iconify())
        wm_min.pack(side="left", fill="both")
        wm_fs = self._make_wm_btn(btn_frame, "⛶", FG_MUTED, ACCENT_GRY,
                                   self._toggle_fullscreen)
        wm_fs.pack(side="left", fill="both")
        # Stored so _switch_theme can rebind the hover colour on theme change.
        self._wm_grey_btns: list[tk.Label] = [wm_min, wm_fs]
        self._make_wm_btn(btn_frame, "✕", FG_PRIMARY, ACCENT_RED,
                          self._close).pack(side="left", fill="both")
        tk.Frame(self.root, height=1, bg=ACCENT).grid(row=0, column=0, sticky="sew")

    def _make_wm_btn(
        self,
        parent,
        text: str,
        fg: str,
        hover_bg: str,
        command: Callable[[], None],
    ) -> tk.Label:
        """Create a window-management button (minimise / fullscreen / close).

        :param parent: Parent widget.
        :param text: Button glyph.
        :param fg: Foreground colour.
        :param hover_bg: Background colour shown on hover.
        :param command: Callback invoked on click.
        :returns: Configured label acting as a clickable button.
        :rtype: tk.Label
        """
        btn = tk.Label(
            parent, text=text, font=_mono(25, bold=True),
            fg=fg, bg=BG_HEADER, padx=35, pady=20,
            cursor="hand2", anchor="center",
        )
        btn.bind("<Enter>", lambda e: btn.configure(bg=hover_bg))
        btn.bind("<Leave>", lambda e: btn.configure(bg=BG_HEADER))
        btn.bind("<Button-1>", lambda e: command())
        return btn

    def _toggle_fullscreen(self) -> None:
        """Toggle between fullscreen and windowed mode."""
        is_fs = self.root.attributes("-fullscreen")
        self.root.attributes("-fullscreen", not is_fs)

    # ── Body ──────────────────────────────────────────────────────────────────

    def _build_body(self) -> None:
        """Build the three-column body layout. Shows an error label on failure."""
        try:
            body = tk.Frame(self.root, bg=BG_ROOT)
            body.grid(row=1, column=0, sticky="nsew")
            body.rowconfigure(0, weight=1)
            body.columnconfigure(0, weight=0, minsize=280)
            body.columnconfigure(1, weight=3, minsize=460)
            body.columnconfigure(2, weight=2, minsize=340)
            self._build_left(body)
            self._build_centre(body)
            self._build_right(body)
        except Exception as e:
            traceback.print_exc()
            tk.Label(
                self.root, text=f"GUI build error:\n{e}",
                fg="red", bg=BG_ROOT, font=FONT_SMALL,
            ).grid(row=1, column=0)

    # ── Left column ───────────────────────────────────────────────────────────

    def _build_left(self, parent) -> None:
        """Build the left panel: state, status dots, containers, mode, filters, source."""
        left = tk.Frame(parent, bg=BG_PANEL, padx=22, pady=22)
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)

        # ── State ─────────────────────────────────────────────────────────────
        _section_label(left, "State").grid(row=0, column=0, sticky="ew", pady=(0, 4))
        self._state_label = tk.Label(
            left, text="Ready", font=FONT_BODY,
            fg=ACCENT_GRN, bg=BG_PANEL, anchor="w", wraplength=230, justify="left",
        )
        self._state_label.grid(row=1, column=0, sticky="ew")
        _separator(left).grid(row=2, column=0, sticky="ew", pady=14)

        # ── Status ────────────────────────────────────────────────────────────
        _section_label(left, "Status").grid(row=3, column=0, sticky="ew", pady=(0, 6))
        sf = tk.Frame(left, bg=BG_PANEL)
        sf.grid(row=4, column=0, sticky="ew")
        self._dot_ros = self._status_row(sf, 0, "ROS2")
        self._dot_vlm = self._status_row(sf, 1, "VLM Server")
        self._dot_cam = self._status_row(sf, 2, "Camera")
        _separator(left).grid(row=5, column=0, sticky="ew", pady=14)

        # ── Containers ────────────────────────────────────────────────────────
        _section_label(left, "Containers").grid(row=6, column=0, sticky="ew", pady=(0, 6))
        size_pill = RoundedFrame(left, radius=14, bg_inner=BG_INPUT, border_color=BORDER)
        size_pill.grid(row=7, column=0, sticky="ew", pady=(0, 6))
        size_pill.inner.columnconfigure(0, weight=1)
        size_pill.inner.columnconfigure(1, weight=1)
        for key, label in [("small", "Small"), ("large", "Large")]:
            btn = RoundedButton(
                size_pill.inner, text=label, font=FONT_SMALL,
                radius=10, padx=20, pady=4,
                bg=BG_INPUT, fg=FG_MUTED, bg_hover=BG_HOVER,
                command=lambda k=key: self._set_container_size(k),
            )
            btn.pack(side="left", expand=True, fill="x")
            self._container_size_btns[key] = btn
        self._set_container_size("large")
        size_pill.inner.update_idletasks()
        size_pill.configure(height=size_pill.inner.winfo_reqheight())
        cf = tk.Frame(left, bg=BG_PANEL)
        cf.grid(row=8, column=0, sticky="ew")
        cf.columnconfigure(1, weight=1)
        for i, mid in enumerate(CONTAINER_IDS):
            base_row = i * 3
            tk.Label(cf, text=f"ID {mid}", font=FONT_SMALL, fg=FG_MUTED,
                     bg=BG_PANEL, anchor="w").grid(
                row=base_row, column=0, sticky="w", padx=(0, 10), pady=(6, 0))
            var = tk.StringVar(value=CONTAINER_COLORS[i])
            self._container_vars[mid] = var
            menu = tk.OptionMenu(cf, var, *CONTAINER_COLORS)
            self._style_menu(menu)
            menu.grid(row=base_row, column=1, sticky="ew", pady=(6, 0))
            dot = tk.Canvas(cf, width=20, height=20, bg=BG_PANEL, highlightthickness=0)
            dot.grid(row=base_row, column=2, padx=(8, 0), pady=(6, 0))
            dot.create_oval(2, 2, 18, 18,
                            fill=COLOR_SWATCHES.get(var.get(), FG_DIM),
                            outline="", tags="swatch")
            var.trace_add("write", lambda *_, d=dot, v=var: self._update_swatch(d, v))
            sf2 = tk.Frame(cf, bg=BG_PANEL)
            sf2.grid(row=base_row + 1, column=1, columnspan=3, sticky="w", pady=(10, 0))
            slot_btns = []
            for si, (r, c) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
                btn = tk.Label(sf2, text=str(si + 1), width=3, font=FONT_TINY,
                               bg=ACCENT_GRN, fg=BG_ROOT, relief="flat", cursor="hand2")
                btn.grid(row=r, column=c, padx=2, pady=2, ipady=3)
                btn.bind("<Button-1>", lambda e, m=mid, s=si: self._toggle_slot(m, s))
                slot_btns.append(btn)
            self._slot_buttons[mid] = slot_btns
        _separator(left).grid(row=9, column=0, sticky="ew", pady=14)

        # ── VLM Consensus ─────────────────────────────────────────────────────
        _section_label(left, "VLM Consensus").grid(row=10, column=0, sticky="ew", pady=(0, 6))
        cf2 = tk.Frame(left, bg=BG_PANEL)
        cf2.grid(row=11, column=0, sticky="ew")
        cf2.columnconfigure(1, weight=1)
        tk.Label(cf2, text="Runs (N):", font=FONT_SMALL, fg=FG_MUTED,
                 bg=BG_PANEL, anchor="w").grid(row=0, column=0, sticky="w", pady=3)
        self._vlm_runs_var = tk.IntVar(value=1)
        tk.Spinbox(cf2, from_=1, to=10, textvariable=self._vlm_runs_var,
                   width=4, font=FONT_SMALL, bg=BG_INPUT, fg=FG_PRIMARY,
                   buttonbackground=BG_INPUT, relief="flat",
                   highlightthickness=1, highlightbackground=BORDER,
                   ).grid(row=0, column=1, sticky="w", padx=(120, 0), pady=3)
        tk.Label(cf2, text="Min agree (K):", font=FONT_SMALL, fg=FG_MUTED,
                 bg=BG_PANEL, anchor="w").grid(row=1, column=0, sticky="w", pady=3)
        self._vlm_consensus_var = tk.IntVar(value=1)
        tk.Spinbox(cf2, from_=1, to=10, textvariable=self._vlm_consensus_var,
                   width=4, font=FONT_SMALL, bg=BG_INPUT, fg=FG_PRIMARY,
                   buttonbackground=BG_INPUT, relief="flat",
                   highlightthickness=1, highlightbackground=BORDER,
                   ).grid(row=1, column=1, sticky="w", padx=(120, 0), pady=3)
        _separator(left).grid(row=12, column=0, sticky="ew", pady=14)

        # ── Mode ──────────────────────────────────────────────────────────────
        _section_label(left, "Mode").grid(row=13, column=0, sticky="ew", pady=(0, 6))
        pill = RoundedFrame(left, radius=14, bg_inner=BG_INPUT, border_color=BORDER)
        pill.grid(row=14, column=0, sticky="ew")
        pill.inner.columnconfigure(0, weight=1)
        pill.inner.columnconfigure(1, weight=1)
        pill.inner.columnconfigure(2, weight=1)
        self._mode_btns = {}
        for key, label, _ in [
            ("normal", "Normal", ACCENT_GRN),
            ("dry_run", "Dry Run", ACCENT_YEL),
            ("vision_only", "Vision Only", ACCENT),
        ]:
            btn = RoundedButton(
                pill.inner, text=label, font=FONT_SMALL,
                radius=10, padx=20, pady=4,
                bg=BG_INPUT, fg=FG_MUTED, bg_hover=BG_HOVER,
                command=lambda k=key: self._set_mode(k),
            )
            btn.pack(side="left", expand=True, fill="x")
            self._mode_btns[key] = btn
        self._set_mode("normal")
        pill.inner.update_idletasks()
        pill.configure(height=pill.inner.winfo_reqheight())

        # ── Validation ───────────────────────────────────────────────────────
        _separator(left).grid(row=15, column=0, sticky="ew", pady=14)
        _section_label(left, "Validation").grid(row=16, column=0, sticky="ew", pady=(0, 6))
        val_pill = RoundedFrame(left, radius=14, bg_inner=BG_INPUT, border_color=BORDER)
        val_pill.grid(row=17, column=0, sticky="ew")
        val_pill.inner.columnconfigure(0, weight=1)
        val_pill.inner.columnconfigure(1, weight=1)
        for key, label in [("val_on", "ON"), ("val_off", "OFF")]:
            btn = RoundedButton(
                val_pill.inner, text=label, font=FONT_SMALL,
                radius=10, padx=20, pady=4,
                bg=BG_INPUT, fg=FG_MUTED, bg_hover=BG_HOVER,
                command=lambda k=key: self._toggle_validation(k),
            )
            btn.pack(side="left", expand=True, fill="x")
            self._validation_btns[key] = btn
        self._toggle_validation("val_on")
        val_pill.inner.update_idletasks()
        val_pill.configure(height=val_pill.inner.winfo_reqheight())
        _separator(left).grid(row=18, column=0, sticky="ew", pady=14)

        # ── Two-stage inspection (Task 2) ─────────────────────────────────────
        # When ON, each detected cylinder is cropped, upscaled, and
        # re-inspected by a second VLM call. Used for fine-grained defect
        # detection in quality-control trials.
        _section_label(left, "Two-stage inspect").grid(row=19, column=0, sticky="ew", pady=(0, 6))
        insp_pill = RoundedFrame(left, radius=14, bg_inner=BG_INPUT, border_color=BORDER)
        insp_pill.grid(row=20, column=0, sticky="ew")
        insp_pill.inner.columnconfigure(0, weight=1)
        insp_pill.inner.columnconfigure(1, weight=1)
        for key, label in [("insp_on", "ON"), ("insp_off", "OFF")]:
            btn = RoundedButton(
                insp_pill.inner, text=label, font=FONT_SMALL,
                radius=10, padx=20, pady=4,
                bg=BG_INPUT, fg=FG_MUTED, bg_hover=BG_HOVER,
                command=lambda k=key: self._toggle_inspection(k),
            )
            btn.pack(side="left", expand=True, fill="x")
            self._inspection_btns[key] = btn
        self._toggle_inspection("insp_off")
        insp_pill.inner.update_idletasks()
        insp_pill.configure(height=insp_pill.inner.winfo_reqheight())
        _separator(left).grid(row=21, column=0, sticky="ew", pady=14)

        # ── Filters ───────────────────────────────────────────────────────────
        _section_label(left, "Filters").grid(row=22, column=0, sticky="ew", pady=(0, 6))
        filter_pill = RoundedFrame(left, radius=14, bg_inner=BG_INPUT, border_color=BORDER)
        filter_pill.grid(row=23, column=0, sticky="ew")
        filter_pill.inner.columnconfigure(0, weight=1)
        filter_pill.inner.columnconfigure(1, weight=1)
        for key, label in [("bg_depth", "Depth BG"), ("bg_color", "Color BG")]:
            btn = RoundedButton(
                filter_pill.inner, text=label, font=FONT_SMALL,
                radius=10, padx=20, pady=4,
                bg=BG_INPUT, fg=FG_MUTED, bg_hover=BG_HOVER,
                command=lambda k=key: self._toggle_filter(k),
            )
            btn.pack(side="left", expand=True, fill="x")
            self._filter_btns[key] = btn
        # Set initial visual states (both filters OFF)
        self._apply_filter_visual("bg_depth", False)
        self._apply_filter_visual("bg_color", False)
        filter_pill.inner.update_idletasks()
        filter_pill.configure(height=filter_pill.inner.winfo_reqheight())
        _separator(left).grid(row=24, column=0, sticky="ew", pady=14)


        # ── Image Source ──────────────────────────────────────────────────────
        _section_label(left, "Image Source").grid(row=25, column=0, sticky="ew", pady=(0, 6))
        src_frame = tk.Frame(left, bg=BG_PANEL)
        src_frame.grid(row=26, column=0, sticky="ew")
        src_frame.columnconfigure(0, weight=1)
        self._dataset_sessions = tk.StringVar(value="— no dataset —")
        self._session_menu = tk.OptionMenu(
            src_frame, self._dataset_sessions, "— no dataset —"
        )
        self._style_menu(self._session_menu)
        self._session_menu.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        self._dataset_sessions.trace_add("write", lambda *_: self._on_dataset_selected())
        self._use_dataset = tk.BooleanVar(value=False)
        nav = tk.Frame(src_frame, bg=BG_PANEL)
        nav.grid(row=2, column=0, sticky="ew")
        nav.columnconfigure(1, weight=1)
        self._frame_prev_btn = tk.Button(
            nav, text="◀", font=FONT_TINY, bg=BG_INPUT, fg=FG_PRIMARY,
            relief="flat", cursor="hand2", command=self._dataset_prev,
            state="disabled",
        )
        self._frame_prev_btn.grid(row=0, column=0, padx=(0, 4))
        self._frame_label = tk.Label(
            nav, text="frame —/—", font=FONT_TINY, fg=FG_MUTED, bg=BG_PANEL
        )
        self._frame_label.grid(row=0, column=1, sticky="ew")
        self._frame_next_btn = tk.Button(
            nav, text="▶", font=FONT_TINY, bg=BG_INPUT, fg=FG_PRIMARY,
            relief="flat", cursor="hand2", command=self._dataset_next,
            state="disabled",
        )
        self._frame_next_btn.grid(row=0, column=2, padx=(4, 0))
        self._refresh_sessions()
        if self._no_camera:
            self.root.after(100, self._auto_enable_dataset)

    def _auto_enable_dataset(self) -> None:
        """Automatically load the latest dataset session when running without a camera."""
        sessions = DatasetCamera.list_sessions("data")
        if sessions:
            self._load_dataset_session(sessions[-1])

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _status_row(self, parent, row: int, label: str) -> tk.Canvas:
        """Add a status dot + label row to the status section.

        :param parent: Parent frame to place the row in.
        :param row: Grid row index.
        :param label: Text label next to the dot.
        :returns: The dot canvas (used later to change its fill colour).
        :rtype: tk.Canvas
        """
        dot = tk.Canvas(parent, width=20, height=20, bg=BG_PANEL, highlightthickness=0)
        dot.grid(row=row, column=0, padx=(0, 10), pady=7)
        dot.create_oval(2, 2, 18, 18, fill=DOT_OFF, outline="", tags="dot")
        tk.Label(parent, text=label, font=FONT_SMALL, fg=FG_PRIMARY,
                 bg=BG_PANEL, anchor="w").grid(row=row, column=1, sticky="w")
        return dot

    def _style_menu(self, menu: tk.OptionMenu) -> None:
        """Apply the dark theme style to an OptionMenu widget."""
        menu.configure(
            bg=BG_INPUT, fg=FG_PRIMARY, activebackground=BG_HOVER,
            activeforeground=FG_PRIMARY, font=FONT_SMALL, relief="flat",
            bd=0, highlightthickness=1, highlightbackground=BORDER,
        )
        menu["menu"].configure(
            bg=BG_INPUT, fg=FG_PRIMARY, activebackground=ACCENT,
            activeforeground=BG_ROOT, font=FONT_SMALL,
        )

    def _update_swatch(self, dot: tk.Canvas, var: tk.StringVar) -> None:
        """Update a colour swatch dot to match the current StringVar value."""
        dot.itemconfig("swatch", fill=COLOR_SWATCHES.get(var.get(), FG_DIM))

    def _toggle_slot(self, container_id: int, slot_idx: int) -> None:
        """Toggle the occupied state of a slot and redraw its button."""
        self._slot_states[container_id][slot_idx] = (
            not self._slot_states[container_id][slot_idx]
        )
        self._redraw_slot(container_id, slot_idx)

    def _redraw_slot(self, container_id: int, slot_idx: int) -> None:
        """Update a slot button colour to reflect its current occupied state."""
        occupied = self._slot_states[container_id][slot_idx]
        btn = self._slot_buttons[container_id][slot_idx]
        btn.configure(bg=ACCENT_RED if occupied else ACCENT_GRN)

    def _set_mode(self, mode: str) -> None:
        """Activate the given pipeline mode and update the mode button visuals."""
        self._mode_var.set(mode)
        mode_colors = {
            "normal": FG_MUTED,
            "dry_run": FG_MUTED,
            "vision_only": FG_MUTED,
        }
        for key, btn in self._mode_btns.items():
            if key == mode:
                btn._bg = mode_colors[key]
                btn._fg = BG_ROOT
            else:
                btn._bg = BG_INPUT
                btn._fg = FG_MUTED
            btn._draw(btn._bg)

    def _toggle_validation(self, key: str) -> None:
        """Toggle validation ON/OFF and update button visuals.

        :param key: ``"val_on"`` or ``"val_off"``.
        :type key: str
        """
        self._skip_validation.set(key == "val_off")
        for k, btn in self._validation_btns.items():
            if k == key:
                btn._bg = FG_MUTED
                btn._fg = BG_ROOT
            else:
                btn._bg = BG_INPUT
                btn._fg = FG_MUTED
            btn._draw(btn._bg)

    def _toggle_inspection(self, key: str) -> None:
        """Toggle two-stage inspection ON/OFF and update button visuals.

        :param key: ``"insp_on"`` or ``"insp_off"``.
        :type key: str
        """
        self._two_stage_inspection.set(key == "insp_on")
        for k, btn in self._inspection_btns.items():
            if k == key:
                btn._bg = FG_MUTED
                btn._fg = BG_ROOT
            else:
                btn._bg = BG_INPUT
                btn._fg = FG_MUTED
            btn._draw(btn._bg)

    def _set_container_size(self, size: str) -> None:
        """Activate the given container size and update button visuals.

        :param size: ``"small"`` or ``"large"``.
        :type size: str
        """
        self._container_size_var.set(size)
        for key, btn in self._container_size_btns.items():
            if key == size:
                btn._bg = FG_MUTED
                btn._fg = BG_ROOT
            else:
                btn._bg = BG_INPUT
                btn._fg = FG_MUTED
            btn._draw(btn._bg)

    def _apply_filter_visual(self, key: str, active: bool) -> None:
        """Update the visual state of a filter button without toggling the var."""
        btn = self._filter_btns.get(key)
        if btn is None:
            return
        if active:
            btn._bg = FG_MUTED
            btn._fg = BG_ROOT
        else:
            btn._bg = BG_INPUT
            btn._fg = FG_MUTED
        btn._draw(btn._bg)

    def _toggle_filter(self, key: str) -> None:
        """Toggle a filter button on/off independently."""
        var = self._filter_bg_depth if key == "bg_depth" else self._filter_bg_color
        new_val = not var.get()
        var.set(new_val)
        self._apply_filter_visual(key, new_val)

    # ── Theme switching ───────────────────────────────────────────────────────

    def _show_crazy_overlay(self) -> None:
        """Display a fullscreen easter-egg overlay when switching to white mode.

        A semi-transparent black frame covers the entire window and shows
        "You are crazy" in large red text.  It dismisses itself after 3 s,
        or immediately when clicked.  The label wraps to a new line when the
        text is wider than the current window width.
        """
        overlay = tk.Frame(self.root, bg="white")
        overlay.place(relx=0, rely=0, relwidth=1, relheight=1)
        overlay.lift()

        # Force geometry to resolve before reading the window width so that
        # wraplength is set to the actual pixel width from the first render.
        overlay.update_idletasks()
        window_width = self.root.winfo_width()

        tk.Label(
            overlay,
            text="The world keeps making better idiots.",
            font=_mono(200, bold=True),
            fg=ACCENT_RED,
            bg="white",
            wraplength=window_width,
            justify="center",
        ).place(relx=0.5, rely=0.5, anchor="center")

        def _dismiss() -> None:
            overlay.destroy()

        overlay.bind("<Button-1>", lambda _: _dismiss())
        self.root.after(3000, _dismiss)

    def _retheme_text_tags(self) -> None:
        """Reconfigure Text-widget tag colours to match the current theme.

        The widget walk in _retheme_widget only updates a widget's base
        bg/fg — it cannot see tag-level colour overrides.  This method
        explicitly reconfigures every tag that uses a theme-dependent colour.
        Semantic colours (ACCENT, ACCENT_GRN, ACCENT_RED) are left unchanged.
        """
        body_size = FONT_BODY[1]
        # Chat panel tags
        self._chat.tag_configure("user_text", foreground=FG_PRIMARY)
        self._chat.tag_configure(
            "user_prefix", foreground=ACCENT, font=_mono(body_size, bold=True)
        )
        self._chat.tag_configure("vlm_text", foreground=FG_PRIMARY)
        self._chat.tag_configure(
            "vlm_prefix", foreground=ACCENT_GRN, font=_mono(body_size, bold=True)
        )
        self._chat.tag_configure("sys_text", foreground=FG_MUTED, font=FONT_SMALL)
        # Tasks panel tags
        self._tasks_text.tag_configure("muted", foreground=FG_MUTED)

    def _switch_theme(self, theme_name: str) -> None:
        """Apply a named theme to every widget in the window.

        Builds a colour-remap table from the current theme to the target
        theme and walks the entire widget tree, reconfiguring bg/fg/related
        options wherever the old colour is found.  Semantic accent colours
        (green, red, yellow) are intentionally left unchanged so status
        indicators and slot buttons keep their meaning.

        :param theme_name: Key into THEMES — either ``"dark"`` or ``"light"``.
        :type theme_name: str
        """
        if theme_name == self._current_theme:
            return
        old_t = THEMES[self._current_theme]
        new_t = THEMES[theme_name]
        color_map: dict[str, str] = {old_t[k]: new_t[k] for k in old_t}
        self._current_theme = theme_name
        # Update module-level colour globals so that any method that reads
        # them directly (e.g. _cmd_focus_in, _cmd_focus_out, _cmd_key_press,
        # _style_menu) automatically picks up the new theme values.
        g = globals()
        for key, value in new_t.items():
            if key in g:
                g[key] = value
        # Rebind the hover colour for the grey wm buttons (minimise / fullscreen).
        # Their <Enter> lambdas capture hover_bg at build time, so a simple remap
        # of the widget's bg is not enough — the binding itself must be replaced.
        for btn in self._wm_grey_btns:
            btn.bind("<Enter>", lambda e, b=btn: b.configure(bg=ACCENT_GRY))
        self._retheme_widget(self.root, color_map)
        self._retheme_text_tags()
        if theme_name == "light":
            self._show_crazy_overlay()
        # After the widget walk, re-apply the correct fg to the command input:
        # if it still shows the placeholder it should use FG_MUTED; if the
        # user has already typed something it should use FG_PRIMARY.
        if self._cmd_text.get("1.0", "end-1c") == self._cmd_placeholder:
            self._cmd_text.configure(fg=FG_MUTED)
        else:
            self._cmd_text.configure(fg=FG_PRIMARY)
        label = "white" if theme_name == "light" else "dark"
        self.chat_sys(f"Switched to {label} mode.")

    def _retheme_widget(self, widget, color_map: dict[str, str]) -> None:
        """Recursively remap themed colours on a widget and all its descendants.

        Handles standard tkinter widgets (Frame, Label, Text, Button,
        OptionMenu, Scrollbar, Spinbox, Canvas) and the custom
        RoundedFrame / RoundedButton canvas subclasses.

        :param widget: Root widget to start the walk from.
        :param color_map: Mapping of old hex colour strings to new ones.
        """
        def _remap(value: str) -> str:
            """Return the remapped colour or the original if not in the map."""
            return color_map.get(value, value)

        # --- RoundedButton (Canvas subclass) ---
        if isinstance(widget, RoundedButton):
            widget._bg = _remap(widget._bg)
            widget._fg = _remap(widget._fg)
            widget._bg_hover = _remap(widget._bg_hover)
            widget.configure(bg=_remap(widget.cget("bg")))
            widget._draw(widget._bg)

        # --- RoundedFrame (Canvas subclass) ---
        elif isinstance(widget, RoundedFrame):
            widget._bg_in = _remap(widget._bg_in)
            widget._border = _remap(widget._border)
            widget.configure(bg=_remap(widget.cget("bg")))
            widget._redraw()
            self._retheme_widget(widget.inner, color_map)

        # --- Plain Canvas (status dots, colour swatches) ---
        elif isinstance(widget, tk.Canvas) and not isinstance(widget, (RoundedFrame, RoundedButton)):
            widget.configure(bg=_remap(widget.cget("bg")))
            # Leave canvas item fills (dot colours, swatches) unchanged —
            # they carry semantic meaning (green = OK, red = error, etc.).

        # --- Text widget ---
        elif isinstance(widget, tk.Text):
            opts: dict[str, str] = {}
            for opt in ("bg", "fg"):
                try:
                    opts[opt] = _remap(widget.cget(opt))
                except Exception:
                    pass
            try:
                opts["insertbackground"] = _remap(widget.cget("insertbackground"))
            except Exception:
                pass
            if opts:
                widget.configure(**opts)

        # --- OptionMenu ---
        # Re-applying _style_menu is more reliable than remapping individual
        # attributes because the module-level globals are already updated at
        # this point, so _style_menu reads the correct new-theme values.
        elif isinstance(widget, tk.OptionMenu):
            self._style_menu(widget)

        # --- Scrollbar ---
        elif isinstance(widget, tk.Scrollbar):
            try:
                widget.configure(
                    bg=_remap(widget.cget("bg")),
                    troughcolor=_remap(widget.cget("troughcolor")),
                )
            except Exception:
                pass

        # --- Spinbox ---
        elif isinstance(widget, tk.Spinbox):
            try:
                widget.configure(
                    bg=_remap(widget.cget("bg")),
                    fg=_remap(widget.cget("fg")),
                    buttonbackground=_remap(widget.cget("buttonbackground")),
                    highlightbackground=_remap(widget.cget("highlightbackground")),
                )
            except Exception:
                pass

        # --- Button ---
        elif isinstance(widget, tk.Button):
            try:
                widget.configure(
                    bg=_remap(widget.cget("bg")),
                    fg=_remap(widget.cget("fg")),
                )
            except Exception:
                pass

        # --- Frame and Label (and other simple widgets) ---
        else:
            for opt in ("bg", "fg"):
                try:
                    widget.configure(**{opt: _remap(widget.cget(opt))})
                except Exception:
                    pass

        # Recurse into children (skip RoundedFrame.inner — already handled above).
        for child in widget.winfo_children():
            if isinstance(widget, RoundedFrame) and child is widget.inner:
                continue
            self._retheme_widget(child, color_map)



    def _build_centre(self, parent) -> None:
        """Build the centre panel: VLM chat history and floating input bubble."""
        centre = tk.Frame(parent, bg=BG_PANEL)
        centre.grid(row=0, column=1, sticky="nsew", padx=(1, 1))
        centre.rowconfigure(0, weight=1)
        centre.columnconfigure(0, weight=1)
        chat_outer = tk.Frame(centre, bg=BG_PANEL)
        chat_outer.grid(row=0, column=0, sticky="nsew")
        chat_outer.rowconfigure(1, weight=1)
        chat_outer.columnconfigure(0, weight=1)
        _section_label(chat_outer, "VLM Chat").grid(
            row=0, column=0, sticky="ew", padx=18, pady=(18, 6)
        )
        chat_card = RoundedFrame(chat_outer, radius=10, bg_inner=BG_CARD)
        chat_card.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 18))
        chat_card.inner.rowconfigure(0, weight=1)
        chat_card.inner.columnconfigure(0, weight=1)
        chat_row = tk.Frame(chat_card.inner, bg=BG_CARD)
        chat_row.grid(row=0, column=0, sticky="nsew")
        chat_row.rowconfigure(0, weight=1)
        chat_row.columnconfigure(0, weight=1)
        self._chat = tk.Text(
            chat_row, bg=BG_CARD, fg=FG_PRIMARY, font=FONT_BODY,
            relief="flat", bd=0, wrap="word", state="disabled",
            cursor="arrow", padx=14, pady=14,
            spacing1=4, spacing3=4, highlightthickness=0,
        )
        self._chat.grid(row=0, column=0, sticky="nsew")
        body_size = FONT_BODY[1]
        self._chat.tag_configure("user_prefix", foreground=ACCENT,
                                 font=_mono(body_size, bold=True))
        self._chat.tag_configure("user_text", foreground=FG_PRIMARY)
        self._chat.tag_configure("vlm_prefix", foreground=ACCENT_GRN,
                                 font=_mono(body_size, bold=True))
        self._chat.tag_configure("vlm_text", foreground=FG_PRIMARY)
        self._chat.tag_configure("sys_text", foreground=FG_MUTED, font=FONT_SMALL)
        self._chat.tag_configure("error_text", foreground=ACCENT_RED)
        sb = tk.Scrollbar(chat_row, command=self._chat.yview, bg=BG_CARD,
                          troughcolor=BG_CARD, highlightthickness=0, bd=0)
        sb.grid(row=0, column=1, sticky="ns")
        self._chat.configure(yscrollcommand=sb.set)
        # Spacer at the bottom so messages aren't hidden behind the input bubble
        tk.Frame(chat_card.inner, bg=BG_CARD, height=120).grid(
            row=1, column=0, columnspan=2, sticky="ew"
        )

        # ── Floating input bubble ──────────────────────────────────────────────
        self._input_bubble = RoundedFrame(
            chat_outer, radius=20,
            bg_inner=BG_INPUT,
            border_color=BORDER_ACC,
            border_width=2,
            bg=BG_CARD,
        )
        self._input_bubble.place(relx=0.5, rely=1.0, relwidth=0.9, anchor="s", y=-80)
        self._input_bubble.inner.columnconfigure(0, weight=1)
        self._input_bubble.inner.rowconfigure(0, weight=0)
        self._input_bubble.inner.rowconfigure(1, weight=0)
        self._cmd_text = tk.Text(
            self._input_bubble.inner, bg=BG_INPUT, fg=FG_MUTED,
            insertbackground=ACCENT, font=FONT_BODY,
            relief="flat", bd=0, highlightthickness=0,
            wrap="word", height=1, padx=14, pady=8,
        )
        self._cmd_text.grid(row=0, column=0, sticky="ew")
        self._cmd_placeholder = "Type a command..."
        self._cmd_text.insert("1.0", self._cmd_placeholder)
        self._cmd_text.bind("<FocusIn>", self._cmd_focus_in)
        self._cmd_text.bind("<FocusOut>", self._cmd_focus_out)
        self._cmd_text.bind("<Key>", self._cmd_key_press)
        self._cmd_text.bind("<Return>", self._cmd_return)
        self._cmd_text.bind("<Shift-Return>", self._cmd_shift_return)
        self._cmd_text.bind("<Configure>", self._auto_resize_cmd)
        self._exec_btn = RoundedButton(
            self._input_bubble.inner, text="Execute",
            command=self._on_execute,
            radius=16, padx=18, pady=6,
            bg=ACCENT, fg=BG_ROOT, bg_hover="#00a8cc",
        )
        self._exec_btn.grid(row=1, column=0, sticky="e", padx=10, pady=(0, 8))
        self.root.after(150, self._fit_input_bubble)

    # ── Right column ──────────────────────────────────────────────────────────

    def _build_right(self, parent) -> None:
        """Build the right panel: camera view, tasks list, and log."""
        right = tk.Frame(parent, bg=BG_PANEL)
        right.grid(row=0, column=2, sticky="nsew", padx=(1, 0))
        right.rowconfigure(0, weight=3)
        right.rowconfigure(2, weight=1)
        right.rowconfigure(4, weight=1)
        right.columnconfigure(0, weight=1)

        img_outer = tk.Frame(right, bg=BG_PANEL, padx=18, pady=18)
        img_outer.grid(row=0, column=0, sticky="nsew")
        img_outer.rowconfigure(1, weight=1)
        img_outer.columnconfigure(0, weight=1)
        _section_label(img_outer, "Camera View").grid(row=0, column=0, sticky="ew")
        img_card = RoundedFrame(img_outer, radius=10, bg_inner=BG_CARD)
        img_card.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        self._img_label = tk.Label(
            img_card.inner, bg=BG_CARD, text="No image captured",
            fg=FG_DIM, font=FONT_SMALL, relief="flat",
        )
        self._img_label.pack(fill="both", expand=True, padx=4, pady=4)
        self._img_label.bind("<Configure>", lambda _: self._render_image())

        _separator(right).grid(row=1, column=0, sticky="ew")

        tasks_outer = tk.Frame(right, bg=BG_PANEL, padx=18, pady=14)
        tasks_outer.grid(row=2, column=0, sticky="nsew")
        tasks_outer.rowconfigure(1, weight=1)
        tasks_outer.columnconfigure(0, weight=1)
        _section_label(tasks_outer, "Tasks").grid(row=0, column=0, sticky="ew")
        tasks_card = RoundedFrame(tasks_outer, radius=10, bg_inner=BG_CARD)
        tasks_card.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        self._tasks_text = tk.Text(
            tasks_card.inner, bg=BG_CARD, fg=FG_PRIMARY,
            font=FONT_SMALL, relief="flat", bd=0,
            state="disabled", cursor="arrow",
            padx=8, pady=6, height=5, highlightthickness=0,
            wrap="word",
        )
        self._tasks_text.pack(fill="both", expand=True)
        self._tasks_text.tag_configure("accepted", foreground=ACCENT_GRN)
        self._tasks_text.tag_configure("rejected", foreground=ACCENT_RED)
        self._tasks_text.tag_configure("muted", foreground=FG_MUTED)

        _separator(right).grid(row=3, column=0, sticky="ew")

        log_outer = tk.Frame(right, bg=BG_PANEL, padx=18, pady=14)
        log_outer.grid(row=4, column=0, sticky="nsew")
        log_outer.rowconfigure(1, weight=1)
        log_outer.columnconfigure(0, weight=1)
        _section_label(log_outer, "Log").grid(row=0, column=0, sticky="ew")
        log_card = RoundedFrame(log_outer, radius=10, bg_inner=BG_CARD)
        log_card.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        self._log_text = tk.Text(
            log_card.inner, bg=BG_CARD, fg=FG_MUTED, font=FONT_TINY,
            relief="flat", bd=0, state="disabled", cursor="arrow",
            padx=8, pady=6, height=6, highlightthickness=0,
        )
        self._log_text.pack(side="left", fill="both", expand=True)
        log_sb = tk.Scrollbar(
            log_card.inner, command=self._log_text.yview, bg=BG_PANEL,
            troughcolor=BG_CARD, highlightthickness=0, bd=0,
        )
        log_sb.pack(side="right", fill="y")
        self._log_text.configure(yscrollcommand=log_sb.set)

    # ── Command input helpers ─────────────────────────────────────────────────

    def _on_execute(self) -> None:
        """Read the command input, validate it, and launch the pipeline thread."""
        if self._busy:
            self.log("Already running")
            return
        command = self._cmd_text.get("1.0", "end-1c").strip()
        if not command or command == self._cmd_placeholder:
            self.log("No command entered")
            return

        # Check for theme-switch commands before forwarding to the VLM pipeline.
        theme_key = THEME_COMMANDS.get(command.lower())
        if theme_key is not None:
            self._cmd_text.delete("1.0", "end")
            self._cmd_text.configure(height=1, fg=FG_MUTED)
            self._cmd_text.insert("1.0", self._cmd_placeholder)
            self.root.after(0, self._fit_input_bubble)
            self._switch_theme(theme_key)
            return

        if self._on_execute_fn is None:
            self.log("No pipeline connected")
            return
        self._cmd_text.delete("1.0", "end")
        self._cmd_text.configure(height=1, fg=FG_MUTED)
        self._cmd_text.insert("1.0", self._cmd_placeholder)
        self.root.after(0, self._fit_input_bubble)
        self.set_busy(True)
        self.chat_user(command)
        self._clear_tasks()
        threading.Thread(
            target=self._on_execute_fn,
            args=(command, self.get_container_map()),
            daemon=True,
        ).start()

    def _cmd_focus_in(self, event=None) -> None:
        """Clear the placeholder text when the command input gains focus."""
        if self._cmd_text.get("1.0", "end-1c") == self._cmd_placeholder:
            self._cmd_text.delete("1.0", "end")
            self._cmd_text.configure(fg=FG_PRIMARY)

    def _cmd_key_press(self, event=None) -> None:
        """Clear the placeholder text on the first keypress and auto-resize."""
        if self._cmd_text.get("1.0", "end-1c") == self._cmd_placeholder:
            self._cmd_text.delete("1.0", "end")
            self._cmd_text.configure(fg=FG_PRIMARY)
        # Schedule resize after the character is inserted (after this event)
        self.root.after(1, self._auto_resize_cmd)

    def _cmd_focus_out(self, event=None) -> None:
        """Restore the placeholder text when the command input loses focus."""
        if not self._cmd_text.get("1.0", "end-1c").strip():
            self._cmd_text.configure(fg=FG_MUTED)
            self._cmd_text.insert("1.0", self._cmd_placeholder)
            self._cmd_text.configure(height=1)
            self.root.after(0, self._fit_input_bubble)

    def _cmd_return(self, event=None) -> str:
        """Execute the command on Enter and suppress the default newline."""
        self._on_execute()
        return "break"

    def _cmd_shift_return(self, event=None) -> str:
        """Insert a newline on Shift+Enter and suppress default behaviour."""
        self._cmd_text.insert("insert", "\n")
        self.root.after(0, self._auto_resize_cmd)
        return "break"

    def _auto_resize_cmd(self, event=None) -> None:
        """Grow or shrink the command text box to fit its content (max 6 lines)."""
        result = self._cmd_text.count("1.0", "end", "displaylines")
        visual_lines = result[0] if result else 1
        self._cmd_text.configure(height=min(max(visual_lines, 1), 6))
        self.root.after(0, self._fit_input_bubble)

    def _fit_input_bubble(self) -> None:
        """Resize and redraw the floating input bubble to wrap its inner content."""
        self._input_bubble.inner.update_idletasks()
        h = self._input_bubble.inner.winfo_reqheight()
        new_h = h + 2
        self._input_bubble.configure(height=new_h)
        self._input_bubble.place_configure(height=new_h)
        self._input_bubble._redraw()

    # ── Status polling ────────────────────────────────────────────────────────

    def _poll_status(self) -> None:
        """Poll the status function every 2 s and update the indicator dots."""
        if self._status_poll is not None:
            try:
                s = self._status_poll()
                self._set_dot(self._dot_ros, DOT_ON if s.get("ros") else DOT_OFF)
                self._set_dot(self._dot_vlm, DOT_ON if s.get("vlm") else DOT_WARN)
                self._set_dot(self._dot_cam, DOT_ON if s.get("cam") else DOT_OFF)
            except Exception:
                pass
        self.root.after(2000, self._poll_status)

    def _set_dot(self, dot: tk.Canvas, color: str) -> None:
        """Set the fill colour of a status indicator dot."""
        dot.itemconfig("dot", fill=color)

    # ── Public API ────────────────────────────────────────────────────────────

    def set_status(self, ros: bool, vlm: bool, cam: bool) -> None:
        """Update the three status indicator dots (thread-safe).

        :param ros: True if ROS 2 is reachable.
        :param vlm: True if the VLM server is ready; shows warning dot otherwise.
        :param cam: True if the camera is active.
        """
        self.root.after(0, self._set_dot, self._dot_ros, DOT_ON if ros else DOT_OFF)
        self.root.after(0, self._set_dot, self._dot_vlm, DOT_ON if vlm else DOT_WARN)
        self.root.after(0, self._set_dot, self._dot_cam, DOT_ON if cam else DOT_OFF)

    def set_state(self, text: str, color: str = FG_PRIMARY) -> None:
        """Update the state label text and colour (thread-safe).

        :param text: State description, e.g. "Moving to pick pose".
        :param color: Foreground hex colour; defaults to FG_PRIMARY.
        """
        self.root.after(0, self._state_label.configure, {"text": text, "fg": color})

    def set_busy(self, busy: bool) -> None:
        """Lock or unlock the Execute button and reset state label when idle.

        :param busy: True to disable the button; False to re-enable it.
        """
        self._busy = busy
        def _update() -> None:
            self._exec_btn.set_state(not busy)
            if not busy:
                self.set_state("Ready", ACCENT_GRN)
        self.root.after(0, _update)

    def log(self, message: str) -> None:
        """Append a timestamped message to the log panel (thread-safe).

        :param message: Text to log.
        """
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {message}\n"
        def _append() -> None:
            self._log_text.configure(state="normal")
            self._log_text.insert("end", line)
            self._log_text.see("end")
            self._log_text.configure(state="disabled")
        self.root.after(0, _append)

    def chat_user(self, text: str) -> None:
        """Append a user message to the chat panel (thread-safe).

        :param text: The command or question the user entered.
        """
        def _append() -> None:
            self._chat.configure(state="normal")
            self._chat.insert("end", "You ", "user_prefix")
            self._chat.insert("end", f"{text}\n\n", "user_text")
            self._chat.see("end")
            self._chat.configure(state="disabled")
        self.root.after(0, _append)

    def chat_vlm(self, text: str) -> None:
        """Append a VLM response to the chat panel (thread-safe).

        :param text: The model's reply text.
        """
        def _append() -> None:
            self._chat.configure(state="normal")
            self._chat.insert("end", "VLM ", "vlm_prefix")
            self._chat.insert("end", f"{text}\n\n", "vlm_text")
            self._chat.see("end")
            self._chat.configure(state="disabled")
        self.root.after(0, _append)

    def chat_sys(self, text: str) -> None:
        """Append a system/pipeline message to the chat panel (thread-safe).

        :param text: Status or informational message.
        """
        def _append() -> None:
            self._chat.configure(state="normal")
            self._chat.insert("end", f"{text}\n\n", "sys_text")
            self._chat.see("end")
            self._chat.configure(state="disabled")
        self.root.after(0, _append)

    def show_tasks(self, valid: list[dict], rejected: list[tuple[dict, str]]) -> None:
        """Populate the tasks panel with accepted and rejected task entries (thread-safe).

        :param valid: List of task dicts with 'object' and 'target' keys.
        :param rejected: List of (task_dict, reason_str) tuples for rejected tasks.
        """
        def _update() -> None:
            self._tasks_text.configure(state="normal")
            self._tasks_text.delete("1.0", "end")
            for task in valid:
                self._tasks_text.insert(
                    "end",
                    f"✔ {task.get('object', '?'):20s} -> {task.get('target', '?')}\n",
                    "accepted",
                )
            for task, reason in rejected:
                self._tasks_text.insert(
                    "end",
                    f"✘ {task.get('object', '?')}\n",
                    "rejected",
                )
                self._tasks_text.insert(
                    "end",
                    f"   {reason}\n",
                    "rejected",
                )
            if not valid and not rejected:
                self._tasks_text.insert("end", "No tasks.", "muted")
            self._tasks_text.configure(state="disabled")
        self.root.after(0, _update)

    def update_image(self, bgr: np.ndarray) -> None:
        """Update the camera view panel with a new BGR frame (thread-safe).

        :param bgr: BGR image array from the camera or dataset.
        """
        def _update() -> None:
            self._last_bgr = bgr
            self._render_image()
        self.root.after(0, _update)

    def get_container_map(self) -> dict[int, str]:
        """Return the current colour assignment for each container.

        :returns: Mapping of marker ID to colour string (e.g. {30: "red", 31: "blue"}).
        :rtype: dict[int, str]
        """
        return {mid: var.get() for mid, var in self._container_vars.items()}

    def get_modes(self) -> dict[str, bool]:
        """Return the active pipeline mode flags.

        :returns: {"dry_run": bool, "vision_only": bool, "skip_validation": bool,
            "two_stage_inspection": bool}.
        :rtype: dict[str, bool]
        """
        mode = self._mode_var.get()
        return {
            "dry_run": mode == "dry_run",
            "vision_only": mode == "vision_only",
            "skip_validation": self._skip_validation.get(),
            "two_stage_inspection": self._two_stage_inspection.get(),
        }

    def get_container_size(self) -> str:
        """Return the currently selected container size.

        :returns: ``"small"`` or ``"large"``.
        :rtype: str
        """
        return self._container_size_var.get()

    def get_filter_modes(self) -> dict[str, bool]:
        """Return the current state of the depth/colour background filters.

        :returns: {"bg_depth": bool, "bg_color": bool}.
        :rtype: dict[str, bool]
        """
        return {
            "bg_depth": self._filter_bg_depth.get(),
            "bg_color": self._filter_bg_color.get(),
        }

    def get_vlm_consensus(self) -> tuple[int, int]:
        """Return the VLM consensus parameters (N runs, K minimum agreement).

        :returns: (n_runs, min_agree) where min_agree <= n_runs.
        :rtype: tuple[int, int]
        """
        n = max(1, self._vlm_runs_var.get())
        k = max(1, min(self._vlm_consensus_var.get(), n))
        return n, k

    def get_dataset_selection(self) -> tuple[bool, str | None]:
        """Return the current dataset source selection.

        :returns: (use_dataset, session_name) where session_name is None if not set.
        :rtype: tuple[bool, str | None]
        """
        if not self._use_dataset.get():
            return False, None
        sel = self._dataset_sessions.get()
        if sel.startswith("—"):
            return True, None
        return True, sel

    def set_dataset_frame_label(self, current: int, total: int) -> None:
        """Update the frame counter label in the image source section (thread-safe).

        :param current: Zero-based index of the current frame.
        :param total: Total number of frames in the dataset.
        """
        self.root.after(0, self._frame_label.configure,
                        {"text": f"frame {current + 1}/{total}"})

    def get_slot_states(self) -> dict[int, list[bool]]:
        """Return a copy of the current slot occupancy state for all containers.

        :returns: {marker_id: [occupied_slot_0, ..., occupied_slot_3]}.
        :rtype: dict[int, list[bool]]
        """
        return {mid: list(slots) for mid, slots in self._slot_states.items()}

    def set_slot(self, container_id: int, slot_idx: int, occupied: bool) -> None:
        """Set the occupancy state of a specific slot (thread-safe).

        :param container_id: ArUco marker ID of the container.
        :param slot_idx: Slot index (0–3).
        :param occupied: True if the slot is now occupied.
        """
        def _update() -> None:
            self._slot_states[container_id][slot_idx] = occupied
            self._redraw_slot(container_id, slot_idx)
        self.root.after(0, _update)

    def reset_slots(self) -> None:
        """Clear all slot occupancy states and reset button colours (thread-safe)."""
        def _reset() -> None:
            for mid in CONTAINER_IDS:
                for si in range(4):
                    self._slot_states[mid][si] = False
                    self._redraw_slot(mid, si)
        self.root.after(0, _reset)

    # ── Dataset helpers ───────────────────────────────────────────────────────

    def _on_source_toggle(self) -> None:
        """Refresh the session list when the image source toggle changes."""
        self._refresh_sessions()

    def _on_dataset_selected(self) -> None:
        """React to a session selection change in the dropdown."""
        if self._loading_dataset:
            # The trace fired because _load_dataset_session itself called
            # _dataset_sessions.set() — ignore to prevent a double load.
            return
        sel = self._dataset_sessions.get()
        if not sel.startswith("—"):
            self._use_dataset.set(True)
            self._load_dataset_session(sel)
        else:
            self._use_dataset.set(False)

    def _on_dataset_selected_manual(self, session_name: str) -> None:
        """Load a specific dataset session selected via the menu."""
        self._use_dataset.set(True)
        self._load_dataset_session(session_name)

    def _on_no_dataset(self) -> None:
        """Reset image source to live camera mode."""
        self._dataset_sessions.set("— no dataset —")
        self._use_dataset.set(False)
        self._dataset_camera = None
        self._frame_prev_btn.configure(state="disabled")
        self._frame_next_btn.configure(state="disabled")
        self._frame_label.configure(text="frame —/—")

    def _refresh_sessions(self) -> None:
        """Rebuild the dataset session dropdown from the data/ folder."""
        sessions = DatasetCamera.list_sessions("data")
        menu = self._session_menu["menu"]
        menu.delete(0, "end")
        if not sessions:
            menu.add_command(
                label="— no sessions found —",
                command=lambda: self._dataset_sessions.set("— no sessions found —"),
            )
            self._dataset_sessions.set("— no sessions found —")
        else:
            menu.add_command(label="— no dataset —", command=self._on_no_dataset)
            for s in sessions:
                menu.add_command(
                    label=s,
                    command=lambda v=s: self._on_dataset_selected_manual(v),
                )
            self._dataset_sessions.set("— no dataset —")

    def _load_dataset_session(self, session_name: str) -> None:
        """Load a dataset session by name and enable frame navigation.

        :param session_name: Folder name under data/ to load.
        """
        # Suppress the trace_add callback while we update the StringVar
        # ourselves — without the guard it would fire _on_dataset_selected
        # which calls _load_dataset_session again, causing a double load.
        self._loading_dataset = True
        self._dataset_sessions.set(session_name)
        self._loading_dataset = False
        self._use_dataset.set(True)
        try:
            self._dataset_camera = DatasetCamera(f"data/{session_name}")
            self._frame_prev_btn.configure(state="normal")
            self._frame_next_btn.configure(state="normal")
            self.set_dataset_frame_label(
                self._dataset_camera.current_index,
                self._dataset_camera.num_frames,
            )
            self.log(
                f"Dataset loaded: {session_name} "
                f"({self._dataset_camera.num_frames} frames)"
            )
        except Exception as e:
            self.log(f"⚠ Could not load dataset '{session_name}': {e}")
            self._dataset_camera = None

    def _dataset_prev(self) -> None:
        """Navigate to the previous dataset frame."""
        if self._dataset_camera is not None:
            self._dataset_camera.prev()
            self.set_dataset_frame_label(
                self._dataset_camera.current_index,
                self._dataset_camera.num_frames,
            )

    def _dataset_next(self) -> None:
        """Navigate to the next dataset frame."""
        if self._dataset_camera is not None:
            self._dataset_camera.next()
            self.set_dataset_frame_label(
                self._dataset_camera.current_index,
                self._dataset_camera.num_frames,
            )

    def _clear_tasks(self) -> None:
        """Clear the tasks panel (thread-safe)."""
        def _clear() -> None:
            self._tasks_text.configure(state="normal")
            self._tasks_text.delete("1.0", "end")
            self._tasks_text.configure(state="disabled")
        self.root.after(0, _clear)

    def _render_image(self) -> None:
        """Scale and display the latest BGR frame in the camera view panel."""
        if self._last_bgr is None or not PIL_AVAILABLE:
            return
        w = self._img_label.winfo_width()
        h = self._img_label.winfo_height()
        if w < 2 or h < 2:
            return
        rgb = cv2.cvtColor(self._last_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img.thumbnail((w, h), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(img)
        self._img_label.configure(image=self._photo, text="")


# ──────────────────────────────────────────────────────────────────────────────
# Standalone smoke test
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Launch the GUI with a fake pipeline for visual testing.

    Usage:
        python gui.py
    """
    import time

    logging.basicConfig(level=logging.INFO)

    def fake_execute(command: str, container_map: dict) -> None:
        time.sleep(0.8)
        gui.set_state("Querying VLM...", ACCENT_YEL)
        time.sleep(1.5)
        gui.chat_vlm(
            "Detected 3 task(s):\n"
            "  1. red cylinder -> red bin (conf: 0.92)\n"
            "  2. blue cylinder -> blue bin (conf: 0.89)\n"
            "  3. green cylinder -> green bin (conf: 0.91)"
        )
        gui.show_tasks(
            valid=[
                {"object": "red cylinder", "target": "red bin"},
                {"object": "blue cylinder", "target": "blue bin"},
                {"object": "green cylinder", "target": "green bin"},
            ],
            rejected=[],
        )
        gui.log("All 3 tasks executed successfully")
        gui.set_busy(False)

    root = tk.Tk()
    gui = PipelineGUI(root, on_execute=fake_execute)
    root.mainloop()


if __name__ == "__main__":
    main()