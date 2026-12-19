"""
VeriScan Desktop Guard — Accuracy-First Windows Floating HUD

Monitors WhatsApp Desktop, Zoom, Microsoft Teams, Discord, Telegram Desktop,
and browser call windows using VeriScan's v3.3.0 cloud detection pipeline without
writing captured frames to disk.
"""

from __future__ import annotations

from collections import deque
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import io
import os
import sys
import threading
import time
from typing import Any

import customtkinter as ctk
import mss
import numpy as np
from PIL import Image, ImageDraw
import pystray
import requests

# ---------------------------------------------------------------------------
# Palette & Constants (Synchronized with VeriScan Dark Mint-Obsidian theme)
# ---------------------------------------------------------------------------
COLORS = {
    "bg_base": "#070B09",
    "bg_surface": "#0F1613",
    "bg_hover": "#141E1A",
    "border": "#1C2A24",
    "border_active": "#2A4238",
    "emerald": "#34D399",
    "emerald_hover": "#2BB885",
    "cyan": "#22D3EE",
    "amber": "#FBBF24",
    "danger": "#F43F5E",
    "text_primary": "#F1F5F9",
    "text_secondary": "#8A9A93",
    "text_muted": "#72877D",
}

PRODUCTION_API_URL = "https://rithwik-14-80--veriscan-backend-fastapi-app.us-east.modal.run"
LOCAL_API_URL = "http://127.0.0.1:8001"

CALL_WINDOW_KEYWORDS = (
    "whatsapp",
    "zoom",
    "teams",
    "discord",
    "telegram",
    "meet",
)

LIVE_TICK_INTERVAL_SEC = 2.0
STREAM_TIMEOUT_SEC = 12.0
DEEP_SCAN_TIMEOUT_SEC = 45.0
STREAM_MAX_DIM = 720
DEEP_SCAN_MAX_DIM = 1280
JPEG_QUALITY = 92
ROLLING_WINDOW_SIZE = 5
SESSION_CAP_SEC = 600.0
NO_FACE_AUTO_PAUSE_SEC = 30.0

WDA_EXCLUDEFROMCAPTURE = 0x00000011
GA_ROOT = 2
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14


def enable_dpi_awareness() -> None:
    """Enable Per-Monitor v2 DPI awareness before creating any GUI windows."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def exclude_window_from_capture(tk_window: ctk.CTk) -> bool:
    """Apply WDA_EXCLUDEFROMCAPTURE so mss screen capture ignores the HUD itself."""
    if sys.platform != "win32":
        return False
    try:
        tk_window.update_idletasks()
        raw_hwnd = int(tk_window.winfo_id())
        user32 = ctypes.windll.user32
        root_hwnd = user32.GetAncestor(raw_hwnd, GA_ROOT) or user32.GetParent(raw_hwnd) or raw_hwnd
        res = user32.SetWindowDisplayAffinity(wintypes.HWND(root_hwnd), wintypes.DWORD(WDA_EXCLUDEFROMCAPTURE))
        return bool(res)
    except Exception:
        return False


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    rect: tuple[int, int, int, int]
    is_priority: bool

    @property
    def label(self) -> str:
        prefix = "[Call] " if self.is_priority else ""
        clean = self.title.strip()
        if len(clean) > 34:
            clean = clean[:31] + "..."
        return f"{prefix}{clean} ({self.hwnd})"


def _get_window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    if sys.platform != "win32":
        return None
    rect = wintypes.RECT()
    try:
        dwmapi = ctypes.windll.dwmapi
        hr = dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            wintypes.DWORD(DWMWA_EXTENDED_FRAME_BOUNDS),
            ctypes.byref(rect),
            ctypes.sizeof(rect),
        )
        if hr == 0:
            return (rect.left, rect.top, rect.right, rect.bottom)
    except Exception:
        pass
    try:
        if ctypes.windll.user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
            return (rect.left, rect.top, rect.right, rect.bottom)
    except Exception:
        pass
    return None


def _is_window_cloaked(hwnd: int) -> bool:
    if sys.platform != "win32":
        return False
    try:
        cloaked = ctypes.c_int(0)
        hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            wintypes.DWORD(DWMWA_CLOAKED),
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return hr == 0 and cloaked.value != 0
    except Exception:
        return False


def list_candidate_windows() -> list[WindowInfo]:
    """Enumerate visible non-tool top-level desktop windows, prioritizing call apps."""
    if sys.platform != "win32":
        return []

    user32 = ctypes.windll.user32
    own_pid = os.getpid()
    found: list[WindowInfo] = []

    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True

        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == own_pid:
            return True

        ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        if ex_style & WS_EX_TOOLWINDOW:
            return True

        if _is_window_cloaked(hwnd):
            return True

        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True

        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = (buf.value or "").strip()
        if not title or title == "Program Manager":
            return True

        rect = _get_window_rect(hwnd)
        if rect is None:
            return True
        w = rect[2] - rect[0]
        h = rect[3] - rect[1]
        if w < 120 or h < 120:
            return True

        lower_title = title.lower()
        is_priority = any(keyword in lower_title for keyword in CALL_WINDOW_KEYWORDS)
        found.append(WindowInfo(hwnd=int(hwnd), title=title, rect=rect, is_priority=is_priority))
        return True

    user32.EnumWindows(enum_proc_type(callback), 0)
    found.sort(key=lambda item: (0 if item.is_priority else 1, item.title.lower()))
    return found


def get_window_capture_state(hwnd: int) -> tuple[str, tuple[int, int, int, int] | None]:
    """Return ('ok'|'minimized'|'missing', rect) for a target Win32 HWND."""
    if sys.platform != "win32" or hwnd <= 0:
        return "missing", None
    user32 = ctypes.windll.user32
    if not user32.IsWindow(wintypes.HWND(hwnd)) or not user32.IsWindowVisible(wintypes.HWND(hwnd)):
        return "missing", None
    if user32.IsIconic(wintypes.HWND(hwnd)):
        return "minimized", None
    rect = _get_window_rect(hwnd)
    if rect is None:
        return "missing", None
    return "ok", rect


def crop_caller_region(raw_img: Image.Image, mask_pip: bool) -> Image.Image:
    """Trim desktop UI chrome and optionally mask the top-right self-view PiP."""
    w, h = raw_img.size
    x0 = int(round(w * 0.02))
    x1 = int(round(w * 0.98))
    y0 = int(round(h * 0.08))
    y1 = int(round(h * 0.86))

    if (x1 - x0) >= 64 and (y1 - y0) >= 64:
        cropped = raw_img.crop((x0, y0, x1, y1))
    else:
        cropped = raw_img.copy()

    if mask_pip:
        cw, ch = cropped.size
        pip_w = int(round(cw * 0.26))
        pip_h = int(round(ch * 0.26))
        if pip_w > 0 and pip_h > 0:
            draw = ImageDraw.Draw(cropped)
            draw.rectangle((cw - pip_w, 0, cw, pip_h), fill=(7, 11, 9))

    return cropped


def downscale_preserve_aspect(img: Image.Image, max_side: int) -> Image.Image:
    """Resize image only if its longest edge exceeds max_side."""
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side or longest <= 0:
        return img
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def inspect_frame_luma(
    img: Image.Image,
    prev_thumb: np.ndarray | None,
    allow_frozen: bool = False,
) -> tuple[str, np.ndarray | None]:
    """Check locally via NumPy whether frame is dark, solid/covered, or unchanged."""
    thumb = np.asarray(img.resize((64, 64), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
    luma_mean = float(thumb.mean())
    luma_std = float(thumb.std())

    if luma_mean < 8.0 or luma_std < 3.5:
        return "blank", thumb

    if not allow_frozen and prev_thumb is not None:
        diff = float(np.mean(np.abs(thumb - prev_thumb)))
        if diff < 0.35:
            return "frozen", thumb

    return "ok", thumb


def create_tray_icon_image() -> Image.Image:
    """Generate a crisp in-memory VeriScan Viewfinder 'V' tray icon (zero file paths)."""
    size = 64
    img = Image.new("RGBA", (size, size), (7, 11, 9, 255))
    draw = ImageDraw.Draw(img)

    # Subtle outer border + emerald corner viewfinder brackets
    draw.rectangle((1, 1, 62, 62), outline=(28, 42, 36, 255), width=2)
    bracket = (52, 211, 153, 255)
    # Top-left
    draw.line([(8, 18), (8, 8), (18, 8)], fill=bracket, width=3)
    # Top-right
    draw.line([(46, 8), (56, 8), (56, 18)], fill=bracket, width=3)
    # Bottom-left
    draw.line([(8, 46), (8, 56), (18, 56)], fill=bracket, width=3)
    # Bottom-right
    draw.line([(46, 56), (56, 56), (56, 46)], fill=bracket, width=3)

    # Center "V"
    draw.line([(19, 19), (32, 46), (45, 19)], fill=(241, 245, 249, 255), width=5)
    draw.line([(23, 21), (32, 40), (41, 21)], fill=bracket, width=2)
    return img


class VeriScanDesktopGuardApp:
    """Floating Always-On-Top Windows HUD for Live Call Guard & 1-Click Deep Scan."""

    def __init__(self) -> None:
        print("[HUD] Initializing...", flush=True)
        ctk.set_appearance_mode("dark")
        self.root = ctk.CTk()
        self.root.title("VeriScan Desktop Guard")
        self.root.configure(fg_color=COLORS["bg_base"])

        self._pos_x = 60
        self._pos_y = 60
        self.window_map: dict[str, WindowInfo] = {}
        self.selected_hwnd: int = 0
        self.mask_pip_var = ctk.BooleanVar(value=True)
        self.backend_mode_var = ctk.StringVar(value="production")

        self.is_live_running = False
        self.live_session_started_at = 0.0
        self.last_face_seen_at = 0.0
        self.rolling_scores: deque[float] = deque(maxlen=ROLLING_WINDOW_SIZE)
        self.prev_luma_thumb: np.ndarray | None = None
        self.frames_scanned = 0

        self.live_inflight_lock = threading.Lock()
        self.live_inflight = False
        self.deep_scan_inflight = False
        self.live_after_id: str | None = None
        self.timer_after_id: str | None = None
        self.stop_event = threading.Event()

        self.settings_visible = False
        self.deep_card_visible = False
        self._drag_origin = (0, 0)

        self.http = requests.Session()
        self._sync_http_proxy_mode()

        self._build_ui()

        # Force initial visible HUD placement at (60, 60) BEFORE tray or network checks
        self.root.overrideredirect(True)
        self.root.update_idletasks()
        self._sync_window_height()
        self.root.deiconify()
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.update_idletasks()
        exclude_window_from_capture(self.root)
        print("[HUD] Window shown at (60, 60)", flush=True)

        # Defer window enumeration slightly so initial paint completes immediately
        self.root.after(20, lambda: self.refresh_windows(auto_select=True))

        # Start system tray cleanly after window is created (detached, never blocking mainloop)
        self.tray_icon: pystray.Icon | None = None
        self._start_tray()

        # Non-blocking background /health ping so slow network/Modal cold starts never freeze startup
        self._start_health_check_async()

    # ------------------------------------------------------------------
    # Networking Helpers
    # ------------------------------------------------------------------
    def _current_base_url(self) -> str:
        return LOCAL_API_URL if self.backend_mode_var.get() == "local" else PRODUCTION_API_URL

    def _sync_http_proxy_mode(self) -> None:
        url = self._current_base_url()
        self.http.trust_env = not ("127.0.0.1" in url or "localhost" in url)

    def _start_health_check_async(self) -> None:
        """Check backend /health in a background daemon thread with short timeout."""
        target_url = self._current_base_url()

        def worker() -> None:
            try:
                sess = requests.Session()
                sess.trust_env = not ("127.0.0.1" in target_url or "localhost" in target_url)
                resp = sess.get(f"{target_url}/health", timeout=4.0)
                if resp.ok:
                    payload = resp.json()
                    model_ready = bool(payload.get("model_ready", True))
                    label = "v3.3 OK" if model_ready else "Warming"
                    color = COLORS["emerald"] if model_ready else COLORS["amber"]
                else:
                    label = f"HTTP {resp.status_code}"
                    color = COLORS["amber"]
            except Exception:
                label = "API Cold"
                color = COLORS["amber"]

            if not self.stop_event.is_set():
                try:
                    self.root.after(
                        0,
                        lambda txt=label, clr=color: self.version_pill.configure(text=txt, text_color=clr),
                    )
                except Exception:
                    pass

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.container = ctk.CTkFrame(
            self.root,
            fg_color=COLORS["bg_surface"],
            border_color=COLORS["border_active"],
            border_width=1,
            corner_radius=14,
        )
        self.container.pack(fill="both", expand=True, padx=2, pady=2)

        # Header Bar (Draggable)
        self.header = ctk.CTkFrame(
            self.container,
            fg_color=COLORS["bg_base"],
            corner_radius=10,
            height=38,
        )
        self.header.pack(fill="x", padx=8, pady=(8, 6))
        self.header.pack_propagate(False)

        self.status_dot = ctk.CTkLabel(
            self.header,
            text="●",
            font=("Segoe UI", 11, "bold"),
            text_color=COLORS["text_muted"],
            width=14,
        )
        self.status_dot.pack(side="left", padx=(10, 4))

        self.title_label = ctk.CTkLabel(
            self.header,
            text="VeriScan Guard",
            font=("Segoe UI", 13, "bold"),
            text_color=COLORS["text_primary"],
        )
        self.title_label.pack(side="left")

        self.version_pill = ctk.CTkLabel(
            self.header,
            text="v3.3",
            font=("Consolas", 10, "bold"),
            text_color=COLORS["emerald"],
            fg_color=COLORS["bg_hover"],
            corner_radius=6,
            padx=6,
            pady=1,
        )
        self.version_pill.pack(side="left", padx=(6, 0))

        self.close_btn = ctk.CTkButton(
            self.header,
            text="X",
            width=24,
            height=24,
            corner_radius=6,
            fg_color="transparent",
            hover_color="#3B151D",
            text_color=COLORS["text_secondary"],
            font=("Segoe UI", 11, "bold"),
            command=self.quit_app,
        )
        self.close_btn.pack(side="right", padx=(2, 6))

        self.hide_btn = ctk.CTkButton(
            self.header,
            text="_",
            width=24,
            height=24,
            corner_radius=6,
            fg_color="transparent",
            hover_color=COLORS["bg_hover"],
            text_color=COLORS["text_secondary"],
            font=("Segoe UI", 11, "bold"),
            command=self.hide_to_tray,
        )
        self.hide_btn.pack(side="right", padx=2)

        self.settings_btn = ctk.CTkButton(
            self.header,
            text="Cfg",
            width=36,
            height=24,
            corner_radius=6,
            fg_color=COLORS["bg_hover"],
            hover_color=COLORS["border_active"],
            text_color=COLORS["text_secondary"],
            font=("Segoe UI", 11, "bold"),
            command=self.toggle_settings,
        )
        self.settings_btn.pack(side="right", padx=2)

        for widget in (self.header, self.status_dot, self.title_label, self.version_pill):
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._on_drag)

        # Target Window Picker Row
        target_row = ctk.CTkFrame(self.container, fg_color="transparent")
        target_row.pack(fill="x", padx=10, pady=(2, 4))

        self.window_var = ctk.StringVar(value="Detecting call windows...")
        self.window_menu = ctk.CTkOptionMenu(
            target_row,
            variable=self.window_var,
            values=["Detecting call windows..."],
            width=242,
            height=30,
            corner_radius=8,
            fg_color=COLORS["bg_base"],
            button_color=COLORS["border"],
            button_hover_color=COLORS["border_active"],
            dropdown_fg_color=COLORS["bg_surface"],
            dropdown_hover_color=COLORS["bg_hover"],
            text_color=COLORS["text_primary"],
            font=("Segoe UI", 11),
            command=self._on_window_selected,
        )
        self.window_menu.pack(side="left", fill="x", expand=True)

        self.refresh_btn = ctk.CTkButton(
            target_row,
            text="Refresh",
            width=60,
            height=30,
            corner_radius=8,
            fg_color=COLORS["bg_hover"],
            hover_color=COLORS["border_active"],
            border_color=COLORS["border"],
            border_width=1,
            text_color=COLORS["text_primary"],
            font=("Segoe UI", 11, "bold"),
            command=lambda: self.refresh_windows(auto_select=False),
        )
        self.refresh_btn.pack(side="right", padx=(6, 0))

        # Status & Rolling Score Card
        self.score_card = ctk.CTkFrame(
            self.container,
            fg_color=COLORS["bg_base"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=10,
        )
        self.score_card.pack(fill="x", padx=10, pady=4)

        score_top = ctk.CTkFrame(self.score_card, fg_color="transparent")
        score_top.pack(fill="x", padx=10, pady=(8, 2))

        self.verdict_label = ctk.CTkLabel(
            score_top,
            text="Paused (Opt-In Ready)",
            font=("Segoe UI", 13, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        )
        self.verdict_label.pack(side="left", fill="x", expand=True)

        self.score_label = ctk.CTkLabel(
            score_top,
            text="--%",
            font=("Consolas", 18, "bold"),
            text_color=COLORS["emerald"],
            anchor="e",
        )
        self.score_label.pack(side="right")

        self.substatus_label = ctk.CTkLabel(
            self.score_card,
            text="Select WhatsApp, Zoom, or Teams & click Start",
            font=("Segoe UI", 11),
            text_color=COLORS["text_secondary"],
            anchor="w",
            wraplength=292,
            justify="left",
        )
        self.substatus_label.pack(fill="x", padx=10, pady=(0, 8))

        # Mask Self-View PiP + Session Meta Row
        options_row = ctk.CTkFrame(self.container, fg_color="transparent")
        options_row.pack(fill="x", padx=10, pady=(2, 4))

        self.pip_switch = ctk.CTkCheckBox(
            options_row,
            text="Mask Self-View PiP",
            variable=self.mask_pip_var,
            checkbox_width=16,
            checkbox_height=16,
            corner_radius=4,
            fg_color=COLORS["emerald"],
            hover_color=COLORS["emerald_hover"],
            border_color=COLORS["border_active"],
            text_color=COLORS["text_secondary"],
            font=("Segoe UI", 11),
        )
        self.pip_switch.pack(side="left")

        self.session_timer_label = ctk.CTkLabel(
            options_row,
            text="Idle · 0 frames",
            font=("Consolas", 10),
            text_color=COLORS["text_muted"],
        )
        self.session_timer_label.pack(side="right")

        # Primary Action Buttons: Start/Pause Live Guard + 1-Click Deep Scan
        actions_row = ctk.CTkFrame(self.container, fg_color="transparent")
        actions_row.pack(fill="x", padx=10, pady=(4, 8))

        self.live_btn = ctk.CTkButton(
            actions_row,
            text="Start Live Guard",
            height=34,
            corner_radius=9,
            fg_color=COLORS["emerald"],
            hover_color=COLORS["emerald_hover"],
            text_color=COLORS["bg_base"],
            font=("Segoe UI", 12, "bold"),
            command=self.toggle_live_guard,
        )
        self.live_btn.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self.deep_scan_btn = ctk.CTkButton(
            actions_row,
            text="Deep Scan",
            width=112,
            height=34,
            corner_radius=9,
            fg_color=COLORS["bg_hover"],
            hover_color=COLORS["border_active"],
            border_color=COLORS["cyan"],
            border_width=1,
            text_color=COLORS["cyan"],
            font=("Segoe UI", 12, "bold"),
            command=self.trigger_deep_scan,
        )
        self.deep_scan_btn.pack(side="right", padx=(5, 0))

        # Collapsible Settings Frame
        self.settings_frame = ctk.CTkFrame(
            self.container,
            fg_color=COLORS["bg_base"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=10,
        )

        ctk.CTkLabel(
            self.settings_frame,
            text="Detection Backend Endpoint",
            font=("Segoe UI", 11, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(fill="x", padx=10, pady=(8, 4))

        mode_row = ctk.CTkFrame(self.settings_frame, fg_color="transparent")
        mode_row.pack(fill="x", padx=10, pady=(0, 4))

        self.prod_radio = ctk.CTkRadioButton(
            mode_row,
            text="Cloud (Modal v3.3)",
            variable=self.backend_mode_var,
            value="production",
            fg_color=COLORS["emerald"],
            hover_color=COLORS["emerald_hover"],
            text_color=COLORS["text_secondary"],
            font=("Segoe UI", 11),
            command=self._on_backend_mode_change,
        )
        self.prod_radio.pack(side="left", padx=(0, 10))

        self.local_radio = ctk.CTkRadioButton(
            mode_row,
            text="Local (127.0.0.1:8001)",
            variable=self.backend_mode_var,
            value="local",
            fg_color=COLORS["emerald"],
            hover_color=COLORS["emerald_hover"],
            text_color=COLORS["text_secondary"],
            font=("Segoe UI", 11),
            command=self._on_backend_mode_change,
        )
        self.local_radio.pack(side="left")

        self.endpoint_url_label = ctk.CTkLabel(
            self.settings_frame,
            text=self._current_base_url(),
            font=("Consolas", 9),
            text_color=COLORS["text_muted"],
            anchor="w",
            wraplength=292,
            justify="left",
        )
        self.endpoint_url_label.pack(fill="x", padx=10, pady=(0, 8))

        # Expandable Deep Scan Mini-Card
        self.deep_card = ctk.CTkFrame(
            self.container,
            fg_color=COLORS["bg_base"],
            border_color=COLORS["border_active"],
            border_width=1,
            corner_radius=10,
        )

        deep_head = ctk.CTkFrame(self.deep_card, fg_color="transparent")
        deep_head.pack(fill="x", padx=10, pady=(8, 2))

        self.deep_title_label = ctk.CTkLabel(
            deep_head,
            text="Deep Scan (v3.3.0 Parity)",
            font=("Segoe UI", 11, "bold"),
            text_color=COLORS["cyan"],
        )
        self.deep_title_label.pack(side="left")

        self.deep_close_btn = ctk.CTkButton(
            deep_head,
            text="Hide",
            width=42,
            height=20,
            corner_radius=6,
            fg_color=COLORS["bg_hover"],
            hover_color=COLORS["border_active"],
            text_color=COLORS["text_secondary"],
            font=("Segoe UI", 10),
            command=self.hide_deep_card,
        )
        self.deep_close_btn.pack(side="right")

        deep_verdict_row = ctk.CTkFrame(self.deep_card, fg_color="transparent")
        deep_verdict_row.pack(fill="x", padx=10, pady=2)

        self.deep_verdict_label = ctk.CTkLabel(
            deep_verdict_row,
            text="--",
            font=("Segoe UI", 13, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        )
        self.deep_verdict_label.pack(side="left", fill="x", expand=True)

        self.deep_score_label = ctk.CTkLabel(
            deep_verdict_row,
            text="--%",
            font=("Consolas", 16, "bold"),
            text_color=COLORS["emerald"],
        )
        self.deep_score_label.pack(side="right")

        self.deep_meta_label = ctk.CTkLabel(
            self.deep_card,
            text="",
            font=("Consolas", 10),
            text_color=COLORS["text_secondary"],
            anchor="w",
            wraplength=292,
            justify="left",
        )
        self.deep_meta_label.pack(fill="x", padx=10, pady=(0, 2))

        self.deep_summary_label = ctk.CTkLabel(
            self.deep_card,
            text="",
            font=("Segoe UI", 11),
            text_color=COLORS["text_secondary"],
            anchor="w",
            wraplength=292,
            justify="left",
        )
        self.deep_summary_label.pack(fill="x", padx=10, pady=(0, 8))

        self._sync_window_height()

    def _sync_window_height(self) -> None:
        """Resize height to fit active panels while keeping top-left coordinates pinned."""
        self.root.update_idletasks()
        try:
            scaling = max(0.5, float(self.root._get_window_scaling()))
        except Exception:
            scaling = 1.0
        logical_h = max(230, int(round(self.container.winfo_reqheight() / scaling)) + 6)
        self.root.geometry(f"332x{logical_h}+{self._pos_x}+{self._pos_y}")

    def _start_drag(self, event: Any) -> None:
        self._drag_origin = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _on_drag(self, event: Any) -> None:
        new_x = event.x_root - self._drag_origin[0]
        new_y = event.y_root - self._drag_origin[1]
        self._pos_x = int(new_x)
        self._pos_y = int(new_y)
        self.root.geometry(f"+{self._pos_x}+{self._pos_y}")

    # ------------------------------------------------------------------
    # Panel & Tray Actions
    # ------------------------------------------------------------------
    def toggle_settings(self) -> None:
        self.settings_visible = not self.settings_visible
        if self.settings_visible:
            self.settings_frame.pack(fill="x", padx=10, pady=(0, 8))
        else:
            self.settings_frame.pack_forget()
        self._sync_window_height()

    def hide_deep_card(self) -> None:
        self.deep_card_visible = False
        self.deep_card.pack_forget()
        self._sync_window_height()

    def _on_backend_mode_change(self) -> None:
        self._sync_http_proxy_mode()
        self.endpoint_url_label.configure(text=self._current_base_url())
        self.version_pill.configure(text="Checking", text_color=COLORS["text_secondary"])
        self._start_health_check_async()

    def _start_tray(self) -> None:
        try:
            menu = pystray.Menu(
                pystray.MenuItem("Show/Hide HUD", lambda _icon, _item: self.root.after(0, self.toggle_visibility)),
                pystray.MenuItem("Switch Target Window", lambda _icon, _item: self.root.after(0, self._tray_switch_window)),
                pystray.MenuItem("Quit", lambda _icon, _item: self.root.after(0, self.quit_app)),
            )
            self.tray_icon = pystray.Icon("VeriScanDesktopGuard", create_tray_icon_image(), "VeriScan Desktop Guard", menu)
            if hasattr(self.tray_icon, "run_detached"):
                self.tray_icon.run_detached()
            else:
                threading.Thread(target=self.tray_icon.run, daemon=True).start()
            print("[HUD] Tray started", flush=True)
        except Exception as exc:
            self.tray_icon = None
            print(f"[HUD] Tray skipped: {exc}", flush=True)

    def hide_to_tray(self) -> None:
        self.root.withdraw()

    def show_from_tray(self) -> None:
        self.root.deiconify()
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.update_idletasks()
        self.root.after(40, lambda: exclude_window_from_capture(self.root))

    def toggle_visibility(self) -> None:
        if self.root.state() == "withdrawn" or not self.root.winfo_viewable():
            self.show_from_tray()
        else:
            self.hide_to_tray()

    def _tray_switch_window(self) -> None:
        self.show_from_tray()
        self.refresh_windows(auto_select=False)
        self.window_menu.focus_set()

    def quit_app(self) -> None:
        self.stop_live_guard("Stopped")
        self.stop_event.set()
        if self.tray_icon is not None:
            try:
                self.tray_icon.stop()
            except Exception:
                pass
        try:
            self.root.destroy()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Target Window Detection & Capture
    # ------------------------------------------------------------------
    def refresh_windows(self, auto_select: bool = False) -> None:
        windows = list_candidate_windows()
        self.window_map = {w.label: w for w in windows}
        if not windows:
            self.selected_hwnd = 0
            self.window_menu.configure(values=["No visible windows found"])
            self.window_var.set("No visible windows found")
            return

        labels = list(self.window_map.keys())
        self.window_menu.configure(values=labels)

        current_match = next((lbl for lbl, info in self.window_map.items() if info.hwnd == self.selected_hwnd), None)
        if not auto_select and current_match:
            self.window_var.set(current_match)
            return

        chosen = windows[0]
        self.selected_hwnd = chosen.hwnd
        self.window_var.set(chosen.label)
        self.prev_luma_thumb = None

    def _on_window_selected(self, label: str) -> None:
        info = self.window_map.get(label)
        if info is not None:
            self.selected_hwnd = info.hwnd
            self.prev_luma_thumb = None
            self.rolling_scores.clear()

    def _capture_clean_caller_frame(self, allow_frozen: bool = False) -> tuple[str, Image.Image | None, str]:
        """
        Capture selected window in memory, trim chrome, mask self-view PiP,
        and reject blank/dark/frozen frames locally before network calls.
        Returns (status, cropped_rgb_pil, detail_message).
        """
        if self.selected_hwnd <= 0:
            return "no_target", None, "Select a target call window first."

        state, rect = get_window_capture_state(self.selected_hwnd)
        if state == "minimized":
            return "minimized", None, "Paused (Window minimized)"
        if state != "ok" or rect is None:
            return "missing", None, "Target window closed. Click Refresh."

        left, top, right, bottom = rect
        try:
            with mss.mss() as sct:
                virt = sct.monitors[0]
                vx0, vy0 = int(virt["left"]), int(virt["top"])
                vx1 = vx0 + int(virt["width"])
                vy1 = vy0 + int(virt["height"])

                cl = max(vx0, left)
                ct = max(vy0, top)
                cr = min(vx1, right)
                cb = min(vy1, bottom)
                cw = cr - cl
                ch = cb - ct
                if cw < 100 or ch < 100:
                    return "blank", None, "Target window off-screen or too small."

                shot = sct.grab({"left": cl, "top": ct, "width": cw, "height": ch})
                raw_img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        except Exception as exc:
            return "capture_error", None, f"Screen capture unavailable: {exc}"

        caller_img = crop_caller_region(raw_img, mask_pip=self.mask_pip_var.get())
        luma_status, thumb = inspect_frame_luma(caller_img, self.prev_luma_thumb, allow_frozen=allow_frozen)
        if luma_status == "blank":
            return "blank", None, "Skipped dark/covered window frame"
        if luma_status == "frozen":
            return "frozen", None, "Skipped frozen frame (no motion)"

        self.prev_luma_thumb = thumb
        return "ok", caller_img, ""

    # ------------------------------------------------------------------
    # Mode 1: Live Call Guard (Opt-In 2.0s Polling + Rolling Consensus)
    # ------------------------------------------------------------------
    def toggle_live_guard(self) -> None:
        if self.is_live_running:
            self.stop_live_guard("Paused by user")
        else:
            self.start_live_guard()

    def start_live_guard(self) -> None:
        if self.selected_hwnd <= 0:
            self.refresh_windows(auto_select=True)
        if self.selected_hwnd <= 0:
            self._set_live_status("Select Window", "--%", "No capture window available.", COLORS["amber"])
            return

        now = time.monotonic()
        self.is_live_running = True
        self.live_session_started_at = now
        self.last_face_seen_at = now
        self.rolling_scores.clear()
        self.prev_luma_thumb = None
        self.frames_scanned = 0

        self.live_btn.configure(
            text="Pause Live Guard",
            fg_color=COLORS["danger"],
            hover_color="#D92D4B",
            text_color=COLORS["text_primary"],
        )
        self._set_live_status("Starting Guard...", "--%", "Capturing caller region every 2.0s.", COLORS["emerald"])
        self._schedule_timer_tick()
        self._run_live_tick()

    def stop_live_guard(self, reason: str = "Paused") -> None:
        self.is_live_running = False
        if self.live_after_id is not None:
            try:
                self.root.after_cancel(self.live_after_id)
            except Exception:
                pass
            self.live_after_id = None
        if self.timer_after_id is not None:
            try:
                self.root.after_cancel(self.timer_after_id)
            except Exception:
                pass
            self.timer_after_id = None

        self.live_btn.configure(
            text="Start Live Guard",
            fg_color=COLORS["emerald"],
            hover_color=COLORS["emerald_hover"],
            text_color=COLORS["bg_base"],
        )
        self.status_dot.configure(text_color=COLORS["text_muted"])
        self.verdict_label.configure(text=reason, text_color=COLORS["text_secondary"])
        self.session_timer_label.configure(text=f"Paused · {self.frames_scanned} frames")

    def _schedule_timer_tick(self) -> None:
        if not self.is_live_running:
            return
        now = time.monotonic()
        elapsed = now - self.live_session_started_at
        remaining = max(0, int(round(SESSION_CAP_SEC - elapsed)))
        mins, secs = divmod(remaining, 60)

        if elapsed >= SESSION_CAP_SEC:
            self.stop_live_guard("Paused (10m limit reached)")
            self.substatus_label.configure(text="10-minute safety auto-pause reached. Click Start to resume.")
            return

        if (now - self.last_face_seen_at) >= NO_FACE_AUTO_PAUSE_SEC:
            self.stop_live_guard("Paused (No face for 30s)")
            self.substatus_label.configure(text="No caller face detected for 30s. Auto-paused to save cost.")
            return

        self.session_timer_label.configure(text=f"{mins:02d}:{secs:02d} left · {self.frames_scanned} frames")
        self.timer_after_id = self.root.after(1000, self._schedule_timer_tick)

    def _run_live_tick(self) -> None:
        if not self.is_live_running or self.stop_event.is_set():
            return

        self.live_after_id = self.root.after(int(LIVE_TICK_INTERVAL_SEC * 1000), self._run_live_tick)

        with self.live_inflight_lock:
            if self.live_inflight:
                return
            self.live_inflight = True

        status, frame_pil, detail = self._capture_clean_caller_frame(allow_frozen=False)
        if status != "ok" or frame_pil is None:
            with self.live_inflight_lock:
                self.live_inflight = False
            if status == "minimized":
                self._set_live_status("Paused (Window minimized)", "--%", "Restore the call window to resume.", COLORS["amber"])
            elif status == "missing":
                self.stop_live_guard("Target window closed")
                self.substatus_label.configure(text=detail)
            elif status in ("blank", "frozen", "capture_error"):
                self.substatus_label.configure(text=detail)
            return

        threading.Thread(
            target=self._send_live_frame_worker,
            args=(frame_pil,),
            daemon=True,
        ).start()

    def _send_live_frame_worker(self, frame_pil: Image.Image) -> None:
        try:
            resized = downscale_preserve_aspect(frame_pil, STREAM_MAX_DIM)
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=JPEG_QUALITY)
            buf.seek(0)

            url = f"{self._current_base_url()}/api/v1/stream/analyze-frame"
            resp = self.http.post(
                url,
                files={"file": ("frame.jpg", buf.getvalue(), "image/jpeg")},
                timeout=STREAM_TIMEOUT_SEC,
            )
            if not resp.ok:
                msg = f"API HTTP {resp.status_code}"
                self.root.after(0, lambda m=msg: self.substatus_label.configure(text=m))
                return

            payload = resp.json()
            self.root.after(0, lambda data=payload: self._handle_live_result(data))
        except Exception:
            self.root.after(0, lambda: self.substatus_label.configure(text="Network timeout reaching VeriScan API."))
        finally:
            with self.live_inflight_lock:
                self.live_inflight = False

    def _handle_live_result(self, data: dict[str, Any]) -> None:
        if not self.is_live_running:
            return

        self.frames_scanned += 1
        face_detected = bool(data.get("face_detected"))
        raw_score = float(data.get("frame_score") or 0.0)
        score_pct = raw_score * 100.0 if raw_score <= 1.0 else raw_score
        latency_ms = int(data.get("latency_ms") or 0)
        fallback = bool(data.get("fallback_active"))
        model_label = "Fallback" if fallback else "Smaug"

        if face_detected:
            self.last_face_seen_at = time.monotonic()
            self.rolling_scores.append(score_pct)
            avg = sum(self.rolling_scores) / len(self.rolling_scores)
            high_count = sum(1 for val in self.rolling_scores if val >= 62.0)

            if avg >= 62.0 and high_count >= 3:
                verdict_text = "Deepfake Caller Alert"
                color = COLORS["danger"]
            elif avg >= 45.0:
                verdict_text = "Monitoring / Uncertain"
                color = COLORS["amber"]
            else:
                verdict_text = "Looks Authentic"
                color = COLORS["emerald"]

            self._set_live_status(
                verdict_text,
                f"{avg:.1f}%",
                f"5-frame avg ({len(self.rolling_scores)}/5) · Last: {score_pct:.1f}% · {model_label} · {latency_ms}ms",
                color,
            )
        else:
            no_face_elapsed = int(round(time.monotonic() - self.last_face_seen_at))
            self.status_dot.configure(text_color=COLORS["amber"])
            self.verdict_label.configure(text="Scanning for Caller Face", text_color=COLORS["amber"])
            self.substatus_label.configure(
                text=f"No face detected ({no_face_elapsed}s/30s auto-pause) · {latency_ms}ms"
            )

    def _set_live_status(self, verdict: str, pct_text: str, subtext: str, color: str) -> None:
        self.status_dot.configure(text_color=color)
        self.verdict_label.configure(text=verdict, text_color=color)
        self.score_label.configure(text=pct_text, text_color=color)
        self.substatus_label.configure(text=subtext)

    # ------------------------------------------------------------------
    # Mode 2: 1-Click Deep Scan (Full v3.3.0 Extension/Web Parity)
    # ------------------------------------------------------------------
    def trigger_deep_scan(self) -> None:
        if self.deep_scan_inflight:
            return
        if self.selected_hwnd <= 0:
            self.refresh_windows(auto_select=True)

        status, frame_pil, detail = self._capture_clean_caller_frame(allow_frozen=True)
        if status != "ok" or frame_pil is None:
            self._show_deep_card(
                verdict="Capture Unavailable",
                score_text="--%",
                color=COLORS["amber"],
                meta="Target window could not be captured",
                summary=detail or "Select an active unminimized call window first.",
            )
            return

        self.deep_scan_inflight = True
        self.deep_scan_btn.configure(state="disabled", text="Scanning...")
        self._show_deep_card(
            verdict="Running Deep Scan...",
            score_text="...",
            color=COLORS["cyan"],
            meta="Lossless PNG -> POST /api/v1/extension/analyze",
            summary="Evaluating Stage 1 + Stage 2 + Dual Face + RAIW parity...",
        )

        threading.Thread(
            target=self._deep_scan_worker,
            args=(frame_pil,),
            daemon=True,
        ).start()

    def _deep_scan_worker(self, frame_pil: Image.Image) -> None:
        try:
            clean_png = downscale_preserve_aspect(frame_pil, DEEP_SCAN_MAX_DIM)
            buf = io.BytesIO()
            clean_png.save(buf, format="PNG")
            buf.seek(0)

            url = f"{self._current_base_url()}/api/v1/extension/analyze"
            resp = self.http.post(
                url,
                files={"file": ("desktop_caller_frame.png", buf.getvalue(), "image/png")},
                timeout=DEEP_SCAN_TIMEOUT_SEC,
            )
            if not resp.ok:
                err_msg = f"Deep Scan failed (HTTP {resp.status_code})."
                self.root.after(0, lambda m=err_msg: self._finish_deep_scan_error(m))
                return

            payload = resp.json()
            self.root.after(0, lambda data=payload: self._finish_deep_scan_success(data))
        except Exception as exc:
            err_msg = f"Deep Scan error: {exc}"
            self.root.after(0, lambda m=err_msg: self._finish_deep_scan_error(m))
        finally:
            self.root.after(0, self._unlock_deep_scan_btn)

    def _unlock_deep_scan_btn(self) -> None:
        self.deep_scan_inflight = False
        self.deep_scan_btn.configure(state="normal", text="Deep Scan")

    def _finish_deep_scan_error(self, message: str) -> None:
        self._show_deep_card(
            verdict="Deep Scan Error",
            score_text="--%",
            color=COLORS["danger"],
            meta="Request failed",
            summary=message,
        )

    def _finish_deep_scan_success(self, data: dict[str, Any]) -> None:
        tier = str(data.get("verdict_tier") or "").lower()
        prob = float(data.get("synthetic_probability") or 0.0)
        verdict = str(data.get("verdict") or "Completed")
        scope = str(data.get("manipulation_scope") or "Full Frame")
        logic_v = str(data.get("logic_version") or "3.3.0")
        td = data.get("technical_details") or {}
        primary_model = str(td.get("primary_model") or "Smaug-AI-Image-Detector")
        short_model = primary_model.split("/")[-1]
        if td.get("fallback_active"):
            short_model = f"{short_model} (Fallback)"

        proc_ms = int(data.get("processing_ms") or 0)
        fs = data.get("forensic_summary") or {}
        summary = str(fs.get("headline") or fs.get("summary") or f"Scope: {scope}")

        if tier == "ai":
            color = COLORS["danger"]
        elif tier in ("uncertain", "partial"):
            color = COLORS["amber"]
        else:
            color = COLORS["emerald"]

        meta = f"v{logic_v} · {short_model} · {scope} · {proc_ms}ms"
        self._show_deep_card(
            verdict=verdict,
            score_text=f"{prob:.1f}%",
            color=color,
            meta=meta,
            summary=summary,
        )

    def _show_deep_card(self, verdict: str, score_text: str, color: str, meta: str, summary: str) -> None:
        self.deep_verdict_label.configure(text=verdict, text_color=color)
        self.deep_score_label.configure(text=score_text, text_color=color)
        self.deep_meta_label.configure(text=meta)
        self.deep_summary_label.configure(text=summary)
        if not self.deep_card_visible:
            self.deep_card_visible = True
            self.deep_card.pack(fill="x", padx=10, pady=(0, 8))
        self._sync_window_height()

    # ------------------------------------------------------------------
    # Entrypoint
    # ------------------------------------------------------------------
    def run(self) -> None:
        self.root.mainloop()


def main() -> int:
    enable_dpi_awareness()
    app = VeriScanDesktopGuardApp()
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
