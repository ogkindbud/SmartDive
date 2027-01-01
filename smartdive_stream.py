#!/usr/bin/env python3
"""SmartDive Delta Vision & Gemini Live Streaming Engine.

Architecture:
- Primary desktop capture: DXGI via ``dxcam`` (BGR numpy arrays, zero color-copy overhead).
  Gracefully falls back to Win32 GDI BitBlt (ctypes -> numpy BGR) or synthetic frames
  on locked desktops / headless / RDP sessions.
- Encoding: C++ OpenCV ``cv2.imencode`` ONLY (Q55 dirty patches, Q60 baseline I-frames).
- Pixel Delta Pipeline:
    * Resize to 768x768 (``cv2.INTER_AREA``).
    * Mask bottom 48px taskbar on BOTH current and baseline frames before ``cv2.absdiff``.
    * < 1.5% changed (and no I-frame trigger): drop frame (0 bytes sent).
    * 1.5% - 35% changed (and no I-frame trigger): crop dirty bounding box, cap to <= 384x384
      preserving aspect ratio, encode JPEG Q55, send video Blob + ``[PATCH x=.. y=.. w=.. h=..]``.
    * > 35% changed, OR foreground window switched, OR < 3 UIA interactive elements
      (game/canvas), OR 30s elapsed since last I-frame, OR no baseline yet:
      send 768x768 JPEG Q60 baseline I-frame and update baseline.
- Active-Window UIA Worker Thread:
    * Polls ONLY the active foreground window every 250ms inside
      ``with auto.UIAutomationInitializerInThread():``.
    * Filters out layout containers while recursing into interactive/readable controls.
    * Emits compact ``+`` / ``-`` / ``~`` diffs with ``(x, y)`` center coordinates.
- Async Drop-Oldest Queue (``asyncio.Queue(maxsize=1)``) so network jitter never causes lag.
- CLI modes:
    * ``--dry-run`` (local capture + UIA + delta diff + OpenCV encode benchmark)
    * ``--ipc`` (NDJSON stdin commands / stdout events for Electron overlay)
    * Direct live session mode (Gemini Live API via ``google-genai``)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
from datetime import datetime, timezone
import getpass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

# Enable Per-Monitor-v2 DPI awareness BEFORE importing smartdive_voice/pyautogui/uiautomation
# (pyautogui otherwise calls legacy SetProcessDPIAware on import and locks out Per-Monitor DPI).
if sys.platform == "win32":
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

try:
    import dxcam
except Exception:  # pragma: no cover - optional in non-Windows environments
    dxcam = None  # type: ignore[assignment]

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - optional on headless machines
    sd = None  # type: ignore[assignment]

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:  # pragma: no cover - allows offline unit checks if SDK absent
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]

try:
    from smartdive_adb import ADBDriver

    HAS_ADB_MODULE = True
except ImportError:
    HAS_ADB_MODULE = False
    ADBDriver = None  # type: ignore[assignment,misc]

try:
    from smartdive_skills import (
        SkillManager,
        TargetWindowFinder,
        compute_dhash,
        crop_frame_to_viewport,
        dhash_distance,
    )

    HAS_SKILLS_MODULE = True
except ImportError:
    HAS_SKILLS_MODULE = False
    SkillManager = None  # type: ignore[assignment,misc]
    TargetWindowFinder = None  # type: ignore[assignment,misc]
    compute_dhash = None  # type: ignore[assignment]
    crop_frame_to_viewport = None  # type: ignore[assignment]
    dhash_distance = None  # type: ignore[assignment]

try:
    from smartdive_voice import (
        SKILL_TOOL_NAMES,
        VISUAL_ACTION_TOOLS,
        ActionExecutor,
        LocalWakeGate,
        VoiceStreamer,
        build_system_instruction,
        get_tool_declarations,
        is_stop_phrase,
        load_config,
        match_wake_phrase,
    )

    HAS_VOICE_MODULE = True
except ImportError:
    HAS_VOICE_MODULE = False
    SKILL_TOOL_NAMES = frozenset()
    VISUAL_ACTION_TOOLS = frozenset()
    ActionExecutor = None  # type: ignore[assignment,misc]
    LocalWakeGate = None  # type: ignore[assignment,misc]
    VoiceStreamer = None  # type: ignore[assignment,misc]

    def load_config(
        path: str = "config.json", name_override: Optional[str] = None
    ) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "assistant_name": "SmartDive",
            "model": "gemini-live-1",
            "api_version": "v1beta",
            "media_resolution": "low",
            "thinking_level": "minimal",
            "fps": 1.0,
            "frame_size": 768,
            "patch_max_dim": 384,
            "taskbar_mask_px": 48,
            "min_diff_ratio": 0.015,
            "max_patch_ratio": 0.35,
            "iframe_interval_seconds": 30.0,
            "jpeg_quality_patch": 55,
            "jpeg_quality_iframe": 60,
            "uia_poll_interval_ms": 250,
            "silence_sleep_seconds": 15.0,
            "sample_rate": 16000,
        }
        p = Path(path)
        if p.is_file():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cfg.update(loaded)
            except Exception:
                pass
        if name_override:
            cfg["assistant_name"] = name_override
        return cfg

    def build_system_instruction(assistant_name: str) -> str:
        return (
            f"You are {assistant_name}, a real-time desktop vision and voice assistant. "
            "Observe desktop I-frames, dirty patches, and UIA control diffs concisely."
        )

    def get_tool_declarations() -> list[Any]:
        return []

    def match_wake_phrase(
        text: str, assistant_name: str = "SmartDive"
    ) -> dict[str, Any]:
        norm = text.strip().lower()
        name_l = assistant_name.strip().lower()
        matched = bool(name_l and name_l in norm)
        return {"matched": matched, "command": text.strip() if matched else ""}

    def is_stop_phrase(
        text: str, assistant_name: Optional[str] = None
    ) -> bool:
        del assistant_name
        norm = text.strip().lower()
        return any(
            phrase in norm
            for phrase in ("stop", "cancel", "never mind", "nevermind", "abort")
        )


LOGGER = logging.getLogger("smartdive.stream")


# ---------------------------------------------------------------------------
# UIA Control Filtering Rules
# ---------------------------------------------------------------------------

EXCLUDED_CONTROL_TYPES: frozenset[str] = frozenset(
    {
        "PaneControl",
        "GroupControl",
        "WindowControl",
        "CustomControl",
        "TitleBarControl",
        "ScrollBarControl",
        "SeparatorControl",
        "ThumbControl",
        "HeaderControl",
        "HeaderItemControl",
        "ToolBarControl",
        "StatusBarControl",
        "MenuBarControl",
    }
)

TRACKED_CONTROL_TYPES: frozenset[str] = frozenset(
    {
        "ButtonControl",
        "EditControl",
        "HyperlinkControl",
        "MenuItemControl",
        "TabItemControl",
        "CheckBoxControl",
        "RadioButtonControl",
        "ComboBoxControl",
        "ListItemControl",
        "TreeItemControl",
        "SliderControl",
        "DocumentControl",
        "TextControl",
    }
)

CONTROL_SHORT_LABELS: dict[str, str] = {
    "ButtonControl": "Btn",
    "EditControl": "Edit",
    "HyperlinkControl": "Link",
    "MenuItemControl": "Menu",
    "TabItemControl": "Tab",
    "CheckBoxControl": "Chk",
    "RadioButtonControl": "Radio",
    "ComboBoxControl": "Combo",
    "ListItemControl": "Item",
    "TreeItemControl": "Tree",
    "SliderControl": "Slider",
    "DocumentControl": "Doc",
    "TextControl": "Txt",
}


# ---------------------------------------------------------------------------
# Win32 Helpers (Screen metrics, foreground window, GDI BitBlt fallback)
# ---------------------------------------------------------------------------


def _enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def get_primary_screen_size() -> tuple[int, int]:
    """Return primary display (width, height) in physical pixels."""
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            w = int(user32.GetSystemMetrics(0))
            h = int(user32.GetSystemMetrics(1))
            if w > 0 and h > 0:
                return (w, h)
        except Exception:
            pass
    return (1920, 1080)


def get_foreground_window_info() -> tuple[int, str]:
    """Return (hwnd, title) of the active foreground window using Win32."""
    if sys.platform != "win32":
        return (0, "")
    try:
        user32 = ctypes.windll.user32
        hwnd = int(user32.GetForegroundWindow() or 0)
        if not hwnd:
            return (0, "")
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        return (hwnd, buf.value.strip())
    except Exception:
        return (0, "")


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", ctypes.c_uint32 * 3),
    ]


class Win32GDICapturer:
    """Fallback desktop capturer using Win32 GDI BitBlt -> numpy BGR array."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Win32 GDI capture requires Windows")
        self._user32 = ctypes.windll.user32
        self._gdi32 = ctypes.windll.gdi32
        self._configure_ctypes()
        self._width = 0
        self._height = 0
        self._hdc_screen: Optional[int] = None
        self._hdc_mem: Optional[int] = None
        self._hbm: Optional[int] = None
        self._old_obj: Optional[int] = None
        self._bmi: Optional[_BITMAPINFO] = None
        self._buf: Optional[np.ndarray] = None
        self._alloc_surfaces()

    def _configure_ctypes(self) -> None:
        u32 = self._user32
        g32 = self._gdi32
        u32.GetDC.argtypes = [ctypes.c_void_p]
        u32.GetDC.restype = ctypes.c_void_p
        u32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        u32.ReleaseDC.restype = ctypes.c_int
        g32.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
        g32.CreateCompatibleDC.restype = ctypes.c_void_p
        g32.CreateCompatibleBitmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        g32.CreateCompatibleBitmap.restype = ctypes.c_void_p
        g32.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        g32.SelectObject.restype = ctypes.c_void_p
        g32.BitBlt.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint32,
        ]
        g32.BitBlt.restype = ctypes.c_int
        g32.GetDIBits.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        g32.GetDIBits.restype = ctypes.c_int
        g32.DeleteObject.argtypes = [ctypes.c_void_p]
        g32.DeleteObject.restype = ctypes.c_int
        g32.DeleteDC.argtypes = [ctypes.c_void_p]
        g32.DeleteDC.restype = ctypes.c_int

    def _alloc_surfaces(self) -> None:
        self.close()
        w, h = get_primary_screen_size()
        hdc_screen = self._user32.GetDC(None)
        if not hdc_screen:
            raise RuntimeError("Win32 GetDC(None) failed")
        hdc_mem = self._gdi32.CreateCompatibleDC(hdc_screen)
        if not hdc_mem:
            self._user32.ReleaseDC(None, hdc_screen)
            raise RuntimeError("Win32 CreateCompatibleDC failed")
        hbm = self._gdi32.CreateCompatibleBitmap(hdc_screen, w, h)
        if not hbm:
            self._gdi32.DeleteDC(hdc_mem)
            self._user32.ReleaseDC(None, hdc_screen)
            raise RuntimeError("Win32 CreateCompatibleBitmap failed")
        old_obj = self._gdi32.SelectObject(hdc_mem, hbm)

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0  # BI_RGB

        self._width = w
        self._height = h
        self._hdc_screen = hdc_screen
        self._hdc_mem = hdc_mem
        self._hbm = hbm
        self._old_obj = old_obj
        self._bmi = bmi
        self._buf = np.empty((h, w, 4), dtype=np.uint8)

    def grab(self) -> Optional[np.ndarray]:
        w, h = get_primary_screen_size()
        if w != self._width or h != self._height:
            self._alloc_surfaces()
        assert (
            self._hdc_mem is not None
            and self._hdc_screen is not None
            and self._hbm is not None
            and self._bmi is not None
            and self._buf is not None
        )
        srccopy = 0x00CC0020
        ok = self._gdi32.BitBlt(
            self._hdc_mem, 0, 0, self._width, self._height, self._hdc_screen, 0, 0, srccopy
        )
        if not ok:
            return None
        lines = self._gdi32.GetDIBits(
            self._hdc_mem,
            self._hbm,
            0,
            self._height,
            self._buf.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(self._bmi),
            0,
        )
        if lines <= 0:
            return None
        return np.ascontiguousarray(self._buf[:, :, :3])

    def close(self) -> None:
        if self._hdc_mem and self._old_obj:
            try:
                self._gdi32.SelectObject(self._hdc_mem, self._old_obj)
            except Exception:
                pass
        if self._hbm:
            try:
                self._gdi32.DeleteObject(self._hbm)
            except Exception:
                pass
        if self._hdc_mem:
            try:
                self._gdi32.DeleteDC(self._hdc_mem)
            except Exception:
                pass
        if self._hdc_screen:
            try:
                self._user32.ReleaseDC(None, self._hdc_screen)
            except Exception:
                pass
        self._hdc_screen = None
        self._hdc_mem = None
        self._hbm = None
        self._old_obj = None


class SyntheticCapturer:
    """Deterministic fallback frame generator when DXGI and GDI are unavailable."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self._width = width
        self._height = height
        self._counter = 0
        self._base = np.full((height, width, 3), 24, dtype=np.uint8)
        cv2.rectangle(self._base, (60, 60), (width - 60, height - 100), (42, 46, 56), -1)
        cv2.rectangle(self._base, (0, height - 60), (width, height), (18, 18, 22), -1)
        cv2.putText(
            self._base,
            "SmartDive Synthetic Fallback",
            (100, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (220, 235, 255),
            2,
            cv2.LINE_AA,
        )

    def grab(self) -> np.ndarray:
        self._counter += 1
        frame = self._base.copy()
        # Every 3rd frame introduce a localized dirty patch (~4% area) for realistic delta benchmarks
        if self._counter % 3 == 0:
            x = 120 + ((self._counter * 47) % 600)
            y = 220 + ((self._counter * 29) % 240)
            color = (
                int((self._counter * 53) % 200 + 40),
                int((self._counter * 97) % 200 + 40),
                int((self._counter * 131) % 200 + 40),
            )
            cv2.rectangle(frame, (x, y), (x + 220, y + 140), color, -1)
        return frame

    def close(self) -> None:
        pass


class ScreenCapturer:
    """Thread-safe unified screen capturer: DXGI (dxcam) -> Win32 GDI -> synthetic with auto-recovery."""

    def __init__(self, prefer_dxgi: bool = True) -> None:
        _enable_dpi_awareness()
        self._lock = threading.RLock()
        self.backend: str = "uninitialized"
        self._dxgi_cam: Any = None
        self._gdi: Optional[Win32GDICapturer] = None
        self._synthetic: Optional[SyntheticCapturer] = None
        self._last_frame: Optional[np.ndarray] = None
        self._dxgi_consecutive_none = 0
        self._gdi_consecutive_none = 0
        self._last_recovery_attempt_ts: float = 0.0
        self._prefer_dxgi: bool = bool(prefer_dxgi)
        self._init_backend(prefer_dxgi=prefer_dxgi)

    def _init_backend(self, prefer_dxgi: bool = True) -> None:
        with self._lock:
            if prefer_dxgi and dxcam is not None:
                try:
                    cam = dxcam.create(output_color="BGR")
                    if cam is not None:
                        first = self._grab_dxgi_frame(cam, new_frame_only=False)
                        if first is not None and isinstance(first, np.ndarray) and first.size > 0:
                            self._dxgi_cam = cam
                            self._last_frame = first
                            self.backend = "dxcam"
                            self._dxgi_consecutive_none = 0
                            LOGGER.info("Capture backend initialized: dxcam (DXGI)")
                            return
                        try:
                            cam.release()
                        except Exception:
                            pass
                        LOGGER.warning(
                            "dxcam initialized but initial DXGI grab returned None; falling back to Win32 GDI."
                        )
                    else:
                        LOGGER.warning(
                            "dxcam.create() returned None; falling back to Win32 GDI."
                        )
                except Exception as exc:
                    LOGGER.warning(
                        "dxcam (DXGI) unavailable (%s: %s); falling back to Win32 GDI.",
                        type(exc).__name__,
                        exc,
                    )

            if sys.platform == "win32":
                try:
                    if self._gdi is not None:
                        try:
                            self._gdi.close()
                        except Exception:
                            pass
                        self._gdi = None
                    gdi = Win32GDICapturer()
                    first = gdi.grab()
                    if first is not None and first.size > 0:
                        self._gdi = gdi
                        self._last_frame = first
                        self.backend = "win32_gdi"
                        self._gdi_consecutive_none = 0
                        LOGGER.info("Capture backend initialized: win32_gdi (BitBlt fallback)")
                        return
                    gdi.close()
                    LOGGER.warning(
                        "Win32 GDI BitBlt returned empty frame; falling back to synthetic frames."
                    )
                except Exception as exc:
                    LOGGER.warning(
                        "Win32 GDI fallback failed (%s: %s); falling back to synthetic frames.",
                        type(exc).__name__,
                        exc,
                    )

            if self._synthetic is None:
                self._synthetic = SyntheticCapturer()
            if self._last_frame is None:
                self._last_frame = self._synthetic.grab()
            self.backend = "synthetic"
            self._last_recovery_attempt_ts = time.monotonic()
            LOGGER.warning("Capture backend initialized: synthetic (headless/locked fallback)")

    @staticmethod
    def _grab_dxgi_frame(cam: Any, new_frame_only: bool) -> Optional[np.ndarray]:
        try:
            return cam.grab(new_frame_only=new_frame_only)
        except TypeError:
            return cam.grab()

    def _fallback_from_dxgi(self, reason: str) -> None:
        with self._lock:
            LOGGER.warning("DXGI runtime failure (%s); switching capture fallback.", reason)
            if self._dxgi_cam is not None:
                try:
                    self._dxgi_cam.release()
                except Exception:
                    pass
                self._dxgi_cam = None
            self._last_recovery_attempt_ts = time.monotonic()
            self._init_backend(prefer_dxgi=False)

    def _maybe_recover_backend(self) -> None:
        """Periodically attempt to restore live DXGI/GDI capture if downgraded after a transient failure."""
        now = time.monotonic()
        if (now - self._last_recovery_attempt_ts) < 15.0:
            return
        self._last_recovery_attempt_ts = now
        if self.backend == "synthetic" and sys.platform == "win32":
            LOGGER.info("Attempting automatic capture backend recovery from synthetic...")
            self._init_backend(prefer_dxgi=self._prefer_dxgi)

    def grab(self) -> tuple[np.ndarray, bool]:
        """Thread-safe capture returning `(frame_bgr, dxgi_unchanged)`."""
        with self._lock:
            if self.backend == "synthetic":
                self._maybe_recover_backend()

            if self.backend == "dxcam" and self._dxgi_cam is not None:
                try:
                    frame = self._grab_dxgi_frame(self._dxgi_cam, new_frame_only=True)
                    if frame is not None and frame.size > 0:
                        self._last_frame = frame
                        self._dxgi_consecutive_none = 0
                        return frame.copy(), False
                    if self._last_frame is not None:
                        self._dxgi_consecutive_none += 1
                        return self._last_frame.copy(), True
                    frame = self._grab_dxgi_frame(self._dxgi_cam, new_frame_only=False)
                    if frame is not None and frame.size > 0:
                        self._last_frame = frame
                        return frame.copy(), False
                    self._fallback_from_dxgi("empty initial frame")
                except Exception as exc:
                    self._fallback_from_dxgi(f"{type(exc).__name__}: {exc}")

            if self.backend == "win32_gdi" and self._gdi is not None:
                try:
                    frame = self._gdi.grab()
                    if frame is not None and frame.size > 0:
                        self._last_frame = frame
                        self._gdi_consecutive_none = 0
                        return frame.copy(), False
                    self._gdi_consecutive_none += 1
                    LOGGER.warning(
                        "Win32 GDI grab returned None (consecutive=%d); keeping last valid frame.",
                        self._gdi_consecutive_none,
                    )
                    if self._gdi_consecutive_none < 5 and self._last_frame is not None:
                        try:
                            self._gdi.close()
                            self._gdi = Win32GDICapturer()
                        except Exception:
                            pass
                        return self._last_frame.copy(), True
                except Exception as exc:
                    self._gdi_consecutive_none += 1
                    LOGGER.warning(
                        "Win32 GDI grab failed (consecutive=%d): %s",
                        self._gdi_consecutive_none,
                        exc,
                    )
                    if self._gdi_consecutive_none < 5 and self._last_frame is not None:
                        return self._last_frame.copy(), True

                if self._gdi is not None:
                    try:
                        self._gdi.close()
                    except Exception:
                        pass
                    self._gdi = None
                if self._synthetic is None:
                    self._synthetic = SyntheticCapturer()
                self.backend = "synthetic"
                self._last_recovery_attempt_ts = time.monotonic()
                LOGGER.warning("Switched to synthetic capture after repeated Win32 GDI failures.")

            assert self._synthetic is not None
            frame = self._synthetic.grab()
            self._last_frame = frame
            return frame, False

    def close(self) -> None:
        with self._lock:
            if self._dxgi_cam is not None:
                try:
                    self._dxgi_cam.release()
                except Exception:
                    pass
                self._dxgi_cam = None
            if self._gdi is not None:
                try:
                    self._gdi.close()
                except Exception:
                    pass
                self._gdi = None
            if self._synthetic is not None:
                try:
                    self._synthetic.close()
                except Exception:
                    pass
                self._synthetic = None


# ---------------------------------------------------------------------------
# Active-Window UIA Worker Thread
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UIElementInfo:
    key: str
    control_type: str
    name: str
    value: str
    cx: int
    cy: int

    def format_line(self, prefix: str) -> str:
        short = CONTROL_SHORT_LABELS.get(self.control_type, self.control_type)
        name_part = f' "{self.name}"' if self.name else ""
        val_part = f' val="{self.value}"' if self.value and self.value != self.name else ""
        return f"{prefix} {short}{name_part}{val_part} ({self.cx},{self.cy})"


@dataclass(frozen=True)
class UIASnapshot:
    hwnd: int = 0
    window_title: str = ""
    elements: dict[str, UIElementInfo] = field(default_factory=dict)
    uia_element_count: Optional[int] = None
    uia_available: bool = False
    timestamp: float = 0.0


def compute_uia_diff(
    prev: Optional[UIASnapshot],
    curr: UIASnapshot,
    max_lines: int = 60,
) -> Optional[str]:
    """Compute a compact +, -, ~ diff between two UIA foreground snapshots."""
    lines: list[str] = []
    win_changed = prev is None or prev.hwnd != curr.hwnd or prev.window_title != curr.window_title
    if win_changed:
        title = curr.window_title.replace('"', "'")[:80]
        count_str = str(curr.uia_element_count) if curr.uia_element_count is not None else "n/a"
        lines.append(f'[UIA win="{title}" hwnd={curr.hwnd} count={count_str}]')

    prev_elems = prev.elements if (prev is not None and prev.hwnd == curr.hwnd) else {}
    curr_elems = curr.elements

    added_keys = [k for k in curr_elems if k not in prev_elems]
    removed_keys = [k for k in prev_elems if k not in curr_elems]
    common_keys = [k for k in curr_elems if k in prev_elems]

    for k in added_keys:
        if len(lines) >= max_lines:
            break
        lines.append(curr_elems[k].format_line("+"))

    for k in common_keys:
        if len(lines) >= max_lines:
            break
        old = prev_elems[k]
        new = curr_elems[k]
        if (
            old.name != new.name
            or old.value != new.value
            or abs(old.cx - new.cx) >= 6
            or abs(old.cy - new.cy) >= 6
        ):
            lines.append(new.format_line("~"))

    for k in removed_keys:
        if len(lines) >= max_lines:
            break
        lines.append(prev_elems[k].format_line("-"))

    if not lines:
        return None
    if len(lines) == 1 and win_changed and not curr_elems and not prev_elems:
        return lines[0]
    return "\n".join(lines)


class UIAWorkerThread:
    """Background thread polling the active foreground window and Windows taskbar via UIA."""

    def __init__(
        self,
        poll_interval_ms: int = 250,
        max_depth: int = 6,
        max_visited: int = 250,
        max_elements: int = 80,
        time_budget_ms: float = 40.0,
    ) -> None:
        self.poll_interval_s = max(0.05, float(poll_interval_ms) / 1000.0)
        self.max_depth = max_depth
        self.max_visited = max_visited
        self.max_elements = max_elements
        self.time_budget_s = max(0.01, float(time_budget_ms) / 1000.0)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._snapshot = UIASnapshot()
        self._prev_snapshot: Optional[UIASnapshot] = None
        self._taskbar_lines: list[str] = []
        self._last_taskbar_poll: float = 0.0
        self._taskbar_sent: bool = False
        self._diff_queue: "queue.Queue[str]" = queue.Queue(maxsize=16)
        self._diff_count = 0
        self._poll_count = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="smartdive-uia-worker", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def get_snapshot(self) -> UIASnapshot:
        with self._lock:
            return self._snapshot

    def get_taskbar_summary(self) -> str:
        with self._lock:
            if not self._taskbar_lines:
                return ""
            return "[TASKBAR coords=0..1000]\n" + "\n".join(self._taskbar_lines)

    def get_context_summary(self, max_elements: int = 35) -> str:
        with self._lock:
            snap = self._snapshot
            tb_lines = list(self._taskbar_lines)
        parts: list[str] = []
        if tb_lines:
            parts.append("[TASKBAR coords=0..1000]\n" + "\n".join(tb_lines))
        title = snap.window_title.replace('"', "'")[:80]
        count_str = str(snap.uia_element_count) if snap.uia_element_count is not None else "n/a"
        win_lines = [f'[UIA win="{title}" hwnd={snap.hwnd} count={count_str} coords=0..1000]']
        for elem in list(snap.elements.values())[:max_elements]:
            win_lines.append(elem.format_line("+"))
        parts.append("\n".join(win_lines))
        return "\n".join(parts)

    def reset_session_diffs(self) -> None:
        with self._lock:
            self._taskbar_sent = False

    def drain_diffs(self) -> list[str]:
        diffs: list[str] = []
        while True:
            try:
                diffs.append(self._diff_queue.get_nowait())
            except queue.Empty:
                break
        return diffs

    @property
    def diff_count(self) -> int:
        with self._lock:
            return self._diff_count

    def _enqueue_diff(self, diff_text: str) -> None:
        with self._lock:
            self._diff_count += 1
        while self._diff_queue.full():
            try:
                self._diff_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._diff_queue.put_nowait(diff_text)
        except queue.Full:
            pass

    def _run(self) -> None:
        auto = None
        if sys.platform == "win32":
            try:
                import uiautomation as _auto

                auto = _auto
            except Exception as exc:
                LOGGER.warning(
                    "uiautomation unavailable (%s: %s); falling back to Win32 foreground window tracking.",
                    type(exc).__name__,
                    exc,
                )

        if auto is not None:
            try:
                with auto.UIAutomationInitializerInThread():
                    auto.SetGlobalSearchTimeout(0.05)
                    while not self._stop_event.is_set():
                        t0 = time.perf_counter()
                        snap = self._poll_foreground_uia(auto)
                        self._publish_snapshot(snap)
                        elapsed = time.perf_counter() - t0
                        wait_s = max(0.0, self.poll_interval_s - elapsed)
                        if self._stop_event.wait(wait_s):
                            break
                return
            except Exception as exc:
                LOGGER.warning(
                    "UIAutomationInitializerInThread failed (%s: %s); degrading to Win32 HWND tracking.",
                    type(exc).__name__,
                    exc,
                )

        # Fallback loop when uiautomation cannot initialize (e.g. sandboxed COM cache)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            hwnd, title = get_foreground_window_info()
            snap = UIASnapshot(
                hwnd=hwnd,
                window_title=title,
                elements={},
                uia_element_count=None,
                uia_available=False,
                timestamp=time.monotonic(),
            )
            self._publish_snapshot(snap)
            elapsed = time.perf_counter() - t0
            wait_s = max(0.0, self.poll_interval_s - elapsed)
            if self._stop_event.wait(wait_s):
                break

    def _publish_snapshot(self, snap: UIASnapshot) -> None:
        prev = self._prev_snapshot
        diff_text = compute_uia_diff(prev, snap)
        self._prev_snapshot = snap
        with self._lock:
            self._snapshot = snap
            self._poll_count += 1
        if diff_text:
            self._enqueue_diff(diff_text)

    @staticmethod
    def _clean_text(text: Any, max_len: int = 64) -> str:
        if not text:
            return ""
        s = " ".join(str(text).split())
        if len(s) > max_len:
            return s[: max_len - 1] + "…"
        return s

    @staticmethod
    def _extract_value(ctrl: Any, control_type: str) -> str:
        if control_type not in (
            "EditControl",
            "ComboBoxControl",
            "SliderControl",
            "DocumentControl",
            "CheckBoxControl",
            "RadioButtonControl",
        ):
            return ""
        try:
            if control_type in ("CheckBoxControl", "RadioButtonControl"):
                tp = ctrl.GetTogglePattern()
                if tp is not None:
                    return f"state={tp.ToggleState}"
            vp = ctrl.GetValuePattern()
            if vp is not None:
                val = vp.Value
                if val:
                    return UIAWorkerThread._clean_text(val, max_len=48)
        except Exception:
            pass
        return ""

    @staticmethod
    def _to_norm_coords(px: int, py: int, screen_w: int, screen_h: int) -> tuple[int, int]:
        nx = int(round((float(px) * 1000.0) / float(max(1, screen_w))))
        ny = int(round((float(py) * 1000.0) / float(max(1, screen_h))))
        return max(0, min(1000, nx)), max(0, min(1000, ny))

    def _poll_taskbar_uia(self, auto: Any, screen_w: int, screen_h: int) -> None:
        now = time.monotonic()
        if (now - self._last_taskbar_poll) < 2.0:
            return
        self._last_taskbar_poll = now
        if sys.platform != "win32":
            return
        try:
            hwnd = int(ctypes.windll.user32.FindWindowW("Shell_TrayWnd", None) or 0)
            if not hwnd:
                return
            tb = auto.ControlFromHandle(hwnd)
            if tb is None:
                return
            lines: list[str] = []
            seen: set[tuple[str, int, int]] = set()
            for ctrl, _depth in auto.WalkControl(tb, maxDepth=8):
                ctype = str(getattr(ctrl, "ControlTypeName", "") or "")
                if ctype not in ("ButtonControl", "MenuItemControl"):
                    continue
                name = self._clean_text(getattr(ctrl, "Name", ""), max_len=64)
                rect = getattr(ctrl, "BoundingRectangle", None)
                if not name or rect is None or rect.width() <= 0 or rect.height() <= 0:
                    continue
                cx = int((rect.left + rect.right) // 2)
                cy = int((rect.top + rect.bottom) // 2)
                nx, ny = self._to_norm_coords(cx, cy, screen_w, screen_h)
                sig = (name, nx, ny)
                if sig in seen:
                    continue
                seen.add(sig)
                lines.append(f'+ Btn "{name}" ({nx},{ny})')
                if len(lines) >= 30:
                    break
            with self._lock:
                changed = lines != self._taskbar_lines
                self._taskbar_lines = lines
                should_emit = bool(lines) and (changed or not self._taskbar_sent)
                if should_emit:
                    self._taskbar_sent = True
            if should_emit:
                self._enqueue_diff("[TASKBAR coords=0..1000]\n" + "\n".join(lines))
        except Exception:
            pass

    def _poll_foreground_uia(self, auto: Any) -> UIASnapshot:
        now = time.monotonic()
        deadline = time.perf_counter() + self.time_budget_s
        hwnd, title = get_foreground_window_info()
        screen_w, screen_h = get_primary_screen_size()
        self._poll_taskbar_uia(auto, screen_w, screen_h)

        try:
            root = auto.GetForegroundControl()
        except Exception:
            root = None

        if root is None:
            return UIASnapshot(
                hwnd=hwnd,
                window_title=title,
                elements={},
                uia_element_count=0,
                uia_available=True,
                timestamp=now,
            )

        try:
            if not hwnd:
                hwnd = int(getattr(root, "NativeWindowHandle", 0) or 0)
            if not title:
                title = self._clean_text(getattr(root, "Name", ""), max_len=80)
        except Exception:
            pass

        elements: dict[str, UIElementInfo] = {}
        key_counts: dict[str, int] = {}
        visited = 0

        # Breadth-first traversal bounded by depth, visited nodes, max elements, and time budget
        stack: list[tuple[Any, int]] = [(root, 0)]
        while stack and visited < self.max_visited and len(elements) < self.max_elements:
            if time.perf_counter() >= deadline:
                break
            ctrl, depth = stack.pop(0)
            visited += 1

            try:
                ctype = str(getattr(ctrl, "ControlTypeName", "") or "")
            except Exception:
                ctype = ""

            if ctype in TRACKED_CONTROL_TYPES and ctype not in EXCLUDED_CONTROL_TYPES:
                try:
                    rect = ctrl.BoundingRectangle
                    if rect is not None and rect.width() > 0 and rect.height() > 0:
                        name = self._clean_text(getattr(ctrl, "Name", ""), max_len=64)
                        val = self._extract_value(ctrl, ctype)
                        # Require non-empty text/name for TextControl
                        if ctype == "TextControl" and not name and not val:
                            pass
                        elif name or val or ctype in ("EditControl", "DocumentControl", "SliderControl"):
                            cx_px = int((rect.left + rect.right) // 2)
                            cy_px = int((rect.top + rect.bottom) // 2)
                            cx, cy = self._to_norm_coords(cx_px, cy_px, screen_w, screen_h)
                            auto_id = self._clean_text(
                                getattr(ctrl, "AutomationId", ""), max_len=40
                            )
                            if auto_id:
                                base_key = f"{ctype}:{auto_id}"
                            elif name:
                                base_key = f"{ctype}:{name}:{cx // 24}:{cy // 24}"
                            else:
                                base_key = f"{ctype}:{cx // 16}:{cy // 16}"
                            occ = key_counts.get(base_key, 0)
                            key_counts[base_key] = occ + 1
                            key = base_key if occ == 0 else f"{base_key}#{occ}"
                            elements[key] = UIElementInfo(
                                key=key,
                                control_type=ctype,
                                name=name,
                                value=val,
                                cx=cx,
                                cy=cy,
                            )
                except Exception:
                    pass

            if depth < self.max_depth:
                try:
                    children = ctrl.GetChildren()
                    if children:
                        for child in children:
                            if len(stack) + visited >= self.max_visited * 2:
                                break
                            stack.append((child, depth + 1))
                except Exception:
                    pass

        return UIASnapshot(
            hwnd=hwnd,
            window_title=title,
            elements=elements,
            uia_element_count=len(elements),
            uia_available=True,
            timestamp=now,
        )


# ---------------------------------------------------------------------------
# Pixel Diff & Delta Vision Pipeline (OpenCV C++ imencode ONLY)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VisionPacket:
    kind: str  # "iframe" or "patch"
    jpeg_bytes: bytes
    changed_ratio: float
    encode_ms: float
    reason: str
    patch_rect: Optional[tuple[int, int, int, int]] = None  # (x, y, w, h) in 768x768 space
    timestamp: float = field(default_factory=time.monotonic)

    @property
    def patch_tag(self) -> Optional[str]:
        if self.kind != "patch" or self.patch_rect is None:
            return None
        x, y, w, h = self.patch_rect
        return f"[PATCH x={x} y={y} w={w} h={h}]"


class DeltaVisionEngine:
    """Thread-safe aspect-preserving pixel diff + OpenCV JPEG delta encoder with canvas throttling."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._lock = threading.RLock()
        self.frame_size = int(config.get("frame_size", 768))
        self.frame_max_dim = int(config.get("frame_max_dim", 768))
        self.patch_max_dim = int(config.get("patch_max_dim", 384))
        self.taskbar_mask_px = max(0, int(config.get("taskbar_mask_px", 48)))
        self.pixel_diff_threshold = int(config.get("pixel_diff_threshold", 15))
        self.min_diff_ratio = float(config.get("min_diff_ratio", 0.015))
        self.max_patch_ratio = float(config.get("max_patch_ratio", 0.35))
        self.canvas_min_diff_ratio = float(config.get("canvas_min_diff_ratio", 0.06))
        self.canvas_iframe_cooldown_seconds = float(
            config.get("canvas_iframe_cooldown_seconds", 6.0)
        )
        self.desktop_frame_cooldown_seconds = float(
            config.get("desktop_frame_cooldown_seconds", 2.0)
        )
        self.window_switch_cooldown_seconds = float(
            config.get("window_switch_cooldown_seconds", 2.0)
        )
        self.canvas_dhash_threshold = int(config.get("canvas_dhash_threshold", 8))
        self.iframe_interval_seconds = float(config.get("iframe_interval_seconds", 45.0))
        self.jpeg_quality_patch = int(config.get("jpeg_quality_patch", 55))
        self.jpeg_quality_iframe = int(config.get("jpeg_quality_iframe", 62))

        self._baseline_bgr: Optional[np.ndarray] = None
        self._baseline_gray_masked: Optional[np.ndarray] = None
        self._last_iframe_ts: float = 0.0
        self._last_packet_ts: float = 0.0
        self._last_canvas_dhash: Optional[int] = None
        self._last_hwnd: Optional[int] = None

        self.skipped_frames = 0
        self.patch_count = 0
        self.iframe_count = 0
        self.total_frames = 0

    def reset_baseline(self) -> None:
        with self._lock:
            self._baseline_bgr = None
            self._baseline_gray_masked = None
            self._last_iframe_ts = 0.0
            self._last_packet_ts = 0.0
            self._last_canvas_dhash = None

    def _resize_frame(self, raw_bgr: np.ndarray) -> np.ndarray:
        src_h, src_w = raw_bgr.shape[:2]
        max_dim = max(320, self.frame_max_dim)
        if src_w <= max_dim and src_h <= max_dim:
            return raw_bgr
        scale = float(max_dim) / float(max(src_w, src_h))
        dst_w = max(2, int(round(src_w * scale)))
        dst_h = max(2, int(round(src_h * scale)))
        return cv2.resize(raw_bgr, (dst_w, dst_h), interpolation=cv2.INTER_AREA)

    def _effective_mask_px(self, frame_h: int) -> int:
        if self.taskbar_mask_px <= 0:
            return 0
        scaled = int(round((float(self.taskbar_mask_px) * float(frame_h)) / float(max(1, self.frame_size))))
        return max(0, min(frame_h - 16, scaled))

    def _encode_jpeg(self, img_bgr: np.ndarray, quality: int) -> tuple[bytes, float]:
        t0 = time.perf_counter()
        ok, buf = cv2.imencode(
            ".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
        encode_ms = (time.perf_counter() - t0) * 1000.0
        if not ok:
            raise RuntimeError("cv2.imencode('.jpg', ...) failed")
        return buf.tobytes(), encode_ms

    def _make_masked_gray(self, frame: np.ndarray, mask_taskbar: bool = True) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if mask_taskbar:
            mask_px = self._effective_mask_px(frame.shape[0])
            if mask_px > 0:
                gray[frame.shape[0] - mask_px :, :] = 0
        return gray

    def encode_full_frame(
        self,
        raw_bgr: np.ndarray,
        *,
        hwnd: Optional[int] = None,
        reason: str = "forced_iframe",
        now: Optional[float] = None,
        cropped_viewport: bool = False,
    ) -> VisionPacket:
        """Encode an aspect-preserving JPEG and sync baseline (thread-safe)."""
        with self._lock:
            ts = time.monotonic() if now is None else now
            self.total_frames += 1
            if hwnd is not None and hwnd != 0:
                self._last_hwnd = hwnd
            curr = self._resize_frame(raw_bgr)
            curr_gray_masked = self._make_masked_gray(curr, mask_taskbar=not cropped_viewport)
            jpeg_bytes, encode_ms = self._encode_jpeg(curr, self.jpeg_quality_iframe)
            self._baseline_bgr = curr.copy()
            self._baseline_gray_masked = curr_gray_masked
            self._last_iframe_ts = ts
            self._last_packet_ts = ts
            if callable(compute_dhash):
                self._last_canvas_dhash = compute_dhash(curr)
            self.iframe_count += 1
            return VisionPacket(
                kind="iframe",
                jpeg_bytes=jpeg_bytes,
                changed_ratio=1.0,
                encode_ms=encode_ms,
                reason=reason,
                timestamp=ts,
            )

    def process_frame(
        self,
        raw_bgr: np.ndarray,
        *,
        hwnd: Optional[int] = None,
        uia_element_count: Optional[int] = None,
        dxgi_unchanged: bool = False,
        now: Optional[float] = None,
        cropped_viewport: bool = False,
    ) -> Optional[VisionPacket]:
        """Evaluate one captured BGR frame and return an I-frame/patch VisionPacket or None."""
        with self._lock:
            ts = time.monotonic() if now is None else now
            self.total_frames += 1

            no_baseline = self._baseline_bgr is None or self._baseline_gray_masked is None
            window_switched = (
                hwnd is not None
                and hwnd != 0
                and self._last_hwnd is not None
                and hwnd != self._last_hwnd
            )
            iframe_due = (not no_baseline) and (
                (ts - self._last_iframe_ts) >= self.iframe_interval_seconds
            )
            low_uia_canvas = cropped_viewport or (
                uia_element_count is not None and uia_element_count < 3
            )

            # Fast-path: DXGI confirmed zero desktop change and no hard I-frame trigger
            if dxgi_unchanged and not (no_baseline or window_switched or iframe_due):
                self.skipped_frames += 1
                return None

            curr = self._resize_frame(raw_bgr)
            frame_h, frame_w = curr.shape[:2]
            curr_gray_masked = self._make_masked_gray(curr, mask_taskbar=not cropped_viewport)
            mask_px = 0 if cropped_viewport else self._effective_mask_px(frame_h)
            active_h = frame_h - mask_px

            if no_baseline or self._baseline_bgr.shape != curr.shape:
                jpeg_bytes, encode_ms = self._encode_jpeg(curr, self.jpeg_quality_iframe)
                self._baseline_bgr = curr.copy()
                self._baseline_gray_masked = curr_gray_masked
                self._last_iframe_ts = ts
                self._last_packet_ts = ts
                if hwnd is not None and hwnd != 0:
                    self._last_hwnd = hwnd
                if callable(compute_dhash):
                    self._last_canvas_dhash = compute_dhash(curr)
                self.iframe_count += 1
                return VisionPacket(
                    kind="iframe",
                    jpeg_bytes=jpeg_bytes,
                    changed_ratio=1.0,
                    encode_ms=encode_ms,
                    reason="initial_baseline",
                    timestamp=ts,
                )

            assert self._baseline_gray_masked is not None and self._baseline_bgr is not None
            diff = cv2.absdiff(curr_gray_masked, self._baseline_gray_masked)
            active_diff = diff[:active_h, :]
            changed_mask = active_diff > self.pixel_diff_threshold
            changed_pixels = int(np.count_nonzero(changed_mask))
            changed_ratio = float(changed_pixels) / float(active_diff.size)

            # Rate-limit rapid window switching (and keep _last_hwnd unchanged when throttled so
            # the settled new window is never dropped after cooldown expires!).
            if window_switched:
                min_switch_cd = (
                    max(self.window_switch_cooldown_seconds, self.canvas_iframe_cooldown_seconds)
                    if low_uia_canvas
                    else self.window_switch_cooldown_seconds
                )
                if (ts - self._last_packet_ts) < min_switch_cd:
                    self.skipped_frames += 1
                    return None
                jpeg_bytes, encode_ms = self._encode_jpeg(curr, self.jpeg_quality_iframe)
                self._baseline_bgr = curr.copy()
                self._baseline_gray_masked = curr_gray_masked
                self._last_iframe_ts = ts
                self._last_packet_ts = ts
                if hwnd is not None and hwnd != 0:
                    self._last_hwnd = hwnd
                if callable(compute_dhash):
                    self._last_canvas_dhash = compute_dhash(curr)
                self.iframe_count += 1
                return VisionPacket(
                    kind="iframe",
                    jpeg_bytes=jpeg_bytes,
                    changed_ratio=changed_ratio,
                    encode_ms=encode_ms,
                    reason="window_switched",
                    timestamp=ts,
                )

            if iframe_due:
                jpeg_bytes, encode_ms = self._encode_jpeg(curr, self.jpeg_quality_iframe)
                self._baseline_bgr = curr.copy()
                self._baseline_gray_masked = curr_gray_masked
                self._last_iframe_ts = ts
                self._last_packet_ts = ts
                if hwnd is not None and hwnd != 0:
                    self._last_hwnd = hwnd
                if callable(compute_dhash):
                    self._last_canvas_dhash = compute_dhash(curr)
                self.iframe_count += 1
                return VisionPacket(
                    kind="iframe",
                    jpeg_bytes=jpeg_bytes,
                    changed_ratio=changed_ratio,
                    encode_ms=encode_ms,
                    reason="iframe_interval",
                    timestamp=ts,
                )

            # Canvas / Game window gating (LDPlayer, etc.):
            # Prevent 1 FPS high-token flooding from gem sparkles / idle sway.
            if low_uia_canvas:
                if changed_ratio < self.canvas_min_diff_ratio:
                    self.skipped_frames += 1
                    return None
                if (ts - self._last_iframe_ts) < self.canvas_iframe_cooldown_seconds:
                    self.skipped_frames += 1
                    return None
                if callable(compute_dhash) and callable(dhash_distance):
                    cur_hash = compute_dhash(curr)
                    if (
                        self._last_canvas_dhash is not None
                        and changed_ratio < 0.22
                        and dhash_distance(cur_hash, self._last_canvas_dhash) < self.canvas_dhash_threshold
                    ):
                        self.skipped_frames += 1
                        return None
                    self._last_canvas_dhash = cur_hash

                jpeg_bytes, encode_ms = self._encode_jpeg(curr, self.jpeg_quality_iframe)
                self._baseline_bgr = curr.copy()
                self._baseline_gray_masked = curr_gray_masked
                self._last_iframe_ts = ts
                self._last_packet_ts = ts
                if hwnd is not None and hwnd != 0:
                    self._last_hwnd = hwnd
                self.iframe_count += 1
                return VisionPacket(
                    kind="iframe",
                    jpeg_bytes=jpeg_bytes,
                    changed_ratio=changed_ratio,
                    encode_ms=encode_ms,
                    reason="canvas_state_change",
                    timestamp=ts,
                )

            if changed_ratio < self.min_diff_ratio:
                self.skipped_frames += 1
                return None

            # Enforce frame-rate cap on normal desktop windows (e.g. playing video / animated tabs)
            if (ts - self._last_packet_ts) < self.desktop_frame_cooldown_seconds:
                self.skipped_frames += 1
                return None

            if changed_ratio > self.max_patch_ratio:
                jpeg_bytes, encode_ms = self._encode_jpeg(curr, self.jpeg_quality_iframe)
                self._baseline_bgr = curr.copy()
                self._baseline_gray_masked = curr_gray_masked
                self._last_iframe_ts = ts
                self._last_packet_ts = ts
                if hwnd is not None and hwnd != 0:
                    self._last_hwnd = hwnd
                self.iframe_count += 1
                return VisionPacket(
                    kind="iframe",
                    jpeg_bytes=jpeg_bytes,
                    changed_ratio=changed_ratio,
                    encode_ms=encode_ms,
                    reason="large_diff",
                    timestamp=ts,
                )

            ys, xs = np.nonzero(changed_mask)
            if ys.size == 0 or xs.size == 0:
                self.skipped_frames += 1
                return None

            pad = 6
            x0 = max(0, int(xs.min()) - pad)
            y0 = max(0, int(ys.min()) - pad)
            x1 = min(frame_w, int(xs.max()) + 1 + pad)
            y1 = min(active_h, int(ys.max()) + 1 + pad)
            w = max(1, x1 - x0)
            h = max(1, y1 - y0)

            patch = curr[y0:y1, x0:x1]
            if w > self.patch_max_dim or h > self.patch_max_dim:
                scale = float(self.patch_max_dim) / float(max(w, h))
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                patch = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA)

            jpeg_bytes, encode_ms = self._encode_jpeg(patch, self.jpeg_quality_patch)

            self._baseline_bgr[y0:y1, x0:x1] = curr[y0:y1, x0:x1]
            self._baseline_gray_masked[y0:y1, x0:x1] = curr_gray_masked[y0:y1, x0:x1]
            self._last_packet_ts = ts
            if hwnd is not None and hwnd != 0:
                self._last_hwnd = hwnd
            self.patch_count += 1

            nx0 = int(round((float(x0) * 1000.0) / float(frame_w)))
            ny0 = int(round((float(y0) * 1000.0) / float(frame_h)))
            nw_norm = max(1, int(round((float(w) * 1000.0) / float(frame_w))))
            nh_norm = max(1, int(round((float(h) * 1000.0) / float(frame_h))))

            return VisionPacket(
                kind="patch",
                jpeg_bytes=jpeg_bytes,
                changed_ratio=changed_ratio,
                encode_ms=encode_ms,
                reason="dirty_patch",
                patch_rect=(nx0, ny0, nw_norm, nh_norm),
                timestamp=ts,
            )


# ---------------------------------------------------------------------------
# Async Drop-Oldest Queue
# ---------------------------------------------------------------------------


def put_drop_oldest(q: "asyncio.Queue[Any]", item: Any) -> bool:
    """Enqueue item into a bounded asyncio.Queue, dropping oldest item if full."""
    dropped = False
    while q.full():
        try:
            q.get_nowait()
            dropped = True
        except asyncio.QueueEmpty:
            break
    q.put_nowait(item)
    return dropped


# ---------------------------------------------------------------------------
# Audio Output Player (24kHz PCM from Gemini Live)
# ---------------------------------------------------------------------------


class AudioOutputPlayer:
    """Non-blocking PCM16 output player for Gemini Live audio responses."""

    def __init__(self, sample_rate: int = 24000, channels: int = 1) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self._buf: "queue.Queue[bytes]" = queue.Queue(maxsize=128)
        self._stream: Any = None
        self._active = False
        self._pending = bytearray()
        self._lock = threading.Lock()

    def start(self) -> None:
        if sd is None or self._active:
            return
        try:
            self._stream = sd.RawOutputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
                blocksize=1024,
                callback=self._callback,
            )
            self._stream.start()
            self._active = True
        except Exception as exc:
            LOGGER.warning("Audio output playback unavailable (%s).", exc)
            self._stream = None
            self._active = False

    def _callback(self, outdata: Any, frames: int, _time_info: Any, _status: Any) -> None:
        needed = frames * self.channels * 2  # int16 = 2 bytes
        with self._lock:
            while len(self._pending) < needed:
                try:
                    self._pending.extend(self._buf.get_nowait())
                except queue.Empty:
                    break
            if len(self._pending) >= needed:
                outdata[:] = bytes(self._pending[:needed])
                del self._pending[:needed]
            else:
                avail = len(self._pending)
                outdata[:avail] = bytes(self._pending)
                outdata[avail:] = b"\x00" * (needed - avail)
                self._pending.clear()

    def has_pending_audio(self) -> bool:
        if not self._active:
            return False
        with self._lock:
            return (not self._buf.empty()) or (len(self._pending) > 0)

    async def wait_until_drained(
        self,
        timeout_s: float = 6.0,
        stop_event: Optional[asyncio.Event] = None,
    ) -> None:
        if not self._active:
            return
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        while time.monotonic() < deadline and self.has_pending_audio():
            if stop_event is not None and stop_event.is_set():
                return
            await asyncio.sleep(0.05)

    def write(self, pcm_bytes: bytes) -> None:
        if not self._active or not pcm_bytes:
            return
        while self._buf.full():
            try:
                self._buf.get_nowait()
            except queue.Empty:
                break
        try:
            self._buf.put_nowait(pcm_bytes)
        except queue.Full:
            pass

    def flush(self) -> None:
        with self._lock:
            self._pending.clear()
        while True:
            try:
                self._buf.get_nowait()
            except queue.Empty:
                break

    def stop(self) -> None:
        self.flush()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._active = False


# ---------------------------------------------------------------------------
# Gemini Live Config Builder
# ---------------------------------------------------------------------------


def _resolve_media_resolution(value: Any) -> Any:
    if genai_types is None:
        return "MEDIA_RESOLUTION_LOW"
    mapping = {
        "low": genai_types.MediaResolution.MEDIA_RESOLUTION_LOW,
        "media_resolution_low": genai_types.MediaResolution.MEDIA_RESOLUTION_LOW,
        "medium": genai_types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
        "media_resolution_medium": genai_types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
        "high": genai_types.MediaResolution.MEDIA_RESOLUTION_HIGH,
        "media_resolution_high": genai_types.MediaResolution.MEDIA_RESOLUTION_HIGH,
    }
    if isinstance(value, genai_types.MediaResolution):
        return value
    key = str(value or "low").strip().lower()
    return mapping.get(key, genai_types.MediaResolution.MEDIA_RESOLUTION_LOW)


def _resolve_thinking_config(level: str = "minimal") -> Any:
    if genai_types is None:
        return None
    try:
        return genai_types.ThinkingConfig(thinking_level=level)
    except Exception:
        try:
            enum_val = getattr(genai_types.ThinkingLevel, level.upper())
            return genai_types.ThinkingConfig(thinking_level=enum_val)
        except Exception:
            try:
                return genai_types.ThinkingConfig(thinking_budget=0)
            except Exception:
                return None


def build_live_connect_config(
    config: dict[str, Any],
    assistant_name: str,
    system_instruction: Optional[str] = None,
    tools: Optional[list[Any]] = None,
    memory_context: Optional[str] = None,
    resume_handle: Optional[str] = None,
) -> Any:
    """Build ``types.LiveConnectConfig`` with pinned memory, compression, and session resumption."""
    if genai_types is None:
        raise RuntimeError("google-genai package is not installed")

    if system_instruction is not None:
        sys_inst = system_instruction
    else:
        screen_size = get_primary_screen_size()
        try:
            sys_inst = build_system_instruction(
                assistant_name,
                screen_size=screen_size,
                memory_context=memory_context,
            )
        except TypeError:
            sys_inst = build_system_instruction(assistant_name)
    tool_list = tools if tools is not None else get_tool_declarations()

    raw_modalities = config.get("response_modalities", ["AUDIO"])
    modalities: list[Any] = []
    for m in raw_modalities:
        if isinstance(m, genai_types.Modality):
            modalities.append(m)
        else:
            name = str(m).strip().upper()
            modalities.append(
                getattr(genai_types.Modality, name, genai_types.Modality.AUDIO)
            )
    if not modalities:
        modalities = [genai_types.Modality.AUDIO]

    sliding_kwargs: dict[str, Any] = {}
    if config.get("compression_target_tokens"):
        sliding_kwargs["target_tokens"] = int(config["compression_target_tokens"])
    comp_kwargs: dict[str, Any] = {
        "sliding_window": genai_types.SlidingWindow(**sliding_kwargs)
    }
    if config.get("compression_trigger_tokens"):
        comp_kwargs["trigger_tokens"] = int(config["compression_trigger_tokens"])

    kwargs: dict[str, Any] = {
        "response_modalities": modalities,
        "media_resolution": _resolve_media_resolution(
            config.get("media_resolution", "low")
        ),
        "context_window_compression": genai_types.ContextWindowCompressionConfig(
            **comp_kwargs
        ),
        "system_instruction": sys_inst,
        "input_audio_transcription": genai_types.AudioTranscriptionConfig(),
        "output_audio_transcription": genai_types.AudioTranscriptionConfig(),
    }

    resumption_cls = getattr(genai_types, "SessionResumptionConfig", None)
    if resumption_cls is not None:
        try:
            kwargs["session_resumption"] = (
                resumption_cls(handle=resume_handle)
                if resume_handle
                else resumption_cls()
            )
        except Exception:
            pass

    thinking_cfg = _resolve_thinking_config(
        str(config.get("thinking_level", "minimal"))
    )
    if thinking_cfg is not None:
        kwargs["thinking_config"] = thinking_cfg

    if tool_list:
        kwargs["tools"] = tool_list

    return genai_types.LiveConnectConfig(**kwargs)


_DPAPI_ENTROPY = b"SmartDive-Gemini-Key-v1"
_DPAPI_DESCRIPTION = "SmartDive Gemini API Key"
_CRYPTPROTECT_UI_FORBIDDEN = 0x1
_KEY_PLACEHOLDERS = {
    "",
    "KEY",
    "YOUR_KEY",
    "YOUR_API_KEY",
    "YOUR_API_KEY_HERE",
    "REPLACE_ME",
}


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _is_usable_api_key(value: Optional[str]) -> bool:
    if not isinstance(value, str):
        return False
    trimmed = value.strip()
    if len(trimmed) < 10 or trimmed.upper() in _KEY_PLACEHOLDERS:
        return False
    if "\n" in trimmed or "\r" in trimmed:
        return False
    return True


def _default_key_file() -> Path:
    return Path(__file__).resolve().parent / "smartdive.key"


def _derive_fallback_aes_key(salt: bytes) -> bytes:
    user = os.environ.get("USERNAME") or os.environ.get("USER") or "user"
    host = os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME") or "host"
    material = f"{user}@{host}:SmartDive-Gemini-Key-v1".encode("utf-8")
    return hashlib.scrypt(material, salt=salt, n=16384, r=8, p=1, dklen=32)


def encrypt_api_key(plaintext: str) -> dict[str, Any]:
    """Encrypt API key using Windows DPAPI (or AES-256-GCM fallback off-Windows)."""
    raw = plaintext.strip().encode("utf-8")
    if not raw:
        raise ValueError("API key cannot be empty")
    if sys.platform == "win32":
        in_buf = ctypes.create_string_buffer(raw, len(raw))
        ent_buf = ctypes.create_string_buffer(_DPAPI_ENTROPY, len(_DPAPI_ENTROPY))
        in_blob = _DATA_BLOB(len(raw), in_buf)
        ent_blob = _DATA_BLOB(len(_DPAPI_ENTROPY), ent_buf)
        out_blob = _DATA_BLOB()
        ok = ctypes.windll.crypt32.CryptProtectData(
            ctypes.byref(in_blob),
            ctypes.c_wchar_p(_DPAPI_DESCRIPTION),
            ctypes.byref(ent_blob),
            None,
            None,
            _CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            raise RuntimeError("Windows DPAPI CryptProtectData failed")
        try:
            cipher_bytes = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(out_blob.pbData)
        return {
            "format": "dpapi-v1",
            "ciphertext": base64.b64encode(cipher_bytes).decode("ascii"),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    salt = os.urandom(16)
    iv = os.urandom(12)
    key = _derive_fallback_aes_key(salt)
    ct_and_tag = AESGCM(key).encrypt(iv, raw, None)
    ct, tag = ct_and_tag[:-16], ct_and_tag[-16:]
    return {
        "format": "aes-256-gcm-v1",
        "salt": base64.b64encode(salt).decode("ascii"),
        "iv": base64.b64encode(iv).decode("ascii"),
        "tag": base64.b64encode(tag).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def decrypt_api_key(envelope: dict[str, Any]) -> Optional[str]:
    """Decrypt a saved smartdive.key envelope."""
    if not isinstance(envelope, dict):
        return None
    fmt = envelope.get("format")
    if fmt == "dpapi-v1" and sys.platform == "win32":
        ct_b64 = envelope.get("ciphertext")
        if not isinstance(ct_b64, str) or not ct_b64:
            return None
        try:
            ct = base64.b64decode(ct_b64)
            in_buf = ctypes.create_string_buffer(ct, len(ct))
            ent_buf = ctypes.create_string_buffer(_DPAPI_ENTROPY, len(_DPAPI_ENTROPY))
            in_blob = _DATA_BLOB(len(ct), in_buf)
            ent_blob = _DATA_BLOB(len(_DPAPI_ENTROPY), ent_buf)
            out_blob = _DATA_BLOB()
            ok = ctypes.windll.crypt32.CryptUnprotectData(
                ctypes.byref(in_blob),
                None,
                ctypes.byref(ent_blob),
                None,
                None,
                _CRYPTPROTECT_UI_FORBIDDEN,
                ctypes.byref(out_blob),
            )
            if not ok:
                return None
            try:
                plain = ctypes.string_at(out_blob.pbData, out_blob.cbData).decode("utf-8")
            finally:
                ctypes.windll.kernel32.LocalFree(out_blob.pbData)
            return plain.strip() if _is_usable_api_key(plain) else None
        except Exception:
            return None

    if fmt == "aes-256-gcm-v1":
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM

            salt = base64.b64decode(envelope["salt"])
            iv = base64.b64decode(envelope["iv"])
            tag = base64.b64decode(envelope["tag"])
            ct = base64.b64decode(envelope["ciphertext"])
            key = _derive_fallback_aes_key(salt)
            plain = AESGCM(key).decrypt(iv, ct + tag, None).decode("utf-8")
            return plain.strip() if _is_usable_api_key(plain) else None
        except Exception:
            return None
    return None


def save_encrypted_api_key(api_key: str, key_path: Optional[Path] = None) -> Path:
    """Encrypt and atomically write Gemini API key to smartdive.key."""
    trimmed = api_key.strip()
    if not _is_usable_api_key(trimmed):
        raise ValueError("Invalid Gemini API key")
    target = key_path or _default_key_file()
    envelope = encrypt_api_key(trimmed)
    tmp = target.with_name(f"{target.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(envelope, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def load_encrypted_api_key(key_path: Optional[Path] = None) -> Optional[str]:
    """Load and decrypt Gemini API key from smartdive.key if present."""
    candidates: list[Path] = []
    if key_path is not None:
        candidates.append(key_path)
    else:
        candidates.append(_default_key_file())
        cwd_key = Path.cwd() / "smartdive.key"
        if cwd_key not in candidates:
            candidates.append(cwd_key)
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        key = decrypt_api_key(data)
        if key:
            return key
    return None


def _load_api_key_from_dotenv(env_path: Optional[Path] = None) -> Optional[str]:
    """Read GEMINI_API_KEY / GOOGLE_API_KEY from a local .env file without extra deps."""
    candidates: list[Path] = []
    if env_path is not None:
        candidates.append(env_path)
    else:
        candidates.append(Path(__file__).resolve().parent / ".env")
        cwd_env = Path.cwd() / ".env"
        if cwd_env not in candidates:
            candidates.append(cwd_env)

    found: dict[str, str] = {}
    for path in candidates:
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError:
            continue
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1].strip()
            if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and _is_usable_api_key(v):
                found[k] = v
        key = found.get("GEMINI_API_KEY") or found.get("GOOGLE_API_KEY")
        if key:
            return key
    return None


def resolve_gemini_api_key(
    env_path: Optional[Path] = None,
    key_path: Optional[Path] = None,
) -> Optional[str]:
    """Return Gemini API key from env, encrypted smartdive.key, or local .env."""
    env_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if _is_usable_api_key(env_key):
        return env_key
    enc_key = load_encrypted_api_key(key_path=key_path)
    if enc_key:
        return enc_key
    return _load_api_key_from_dotenv(env_path=env_path)


def create_genai_client(config: dict[str, Any]) -> Any:
    """Create a ``google.genai.Client`` configured with ``api_version``."""
    if genai is None:
        raise RuntimeError(
            "google-genai is not installed. Run: pip install google-genai"
        )
    api_key = resolve_gemini_api_key()
    if not api_key:
        raise RuntimeError(
            "Missing Gemini API key. Save one via the SmartDive prompt (encrypted in smartdive.key) or put GEMINI_API_KEY=<key> in .env."
        )
    api_version = str(config.get("api_version", "v1beta"))
    return genai.Client(api_key=api_key, http_options={"api_version": api_version})


# ---------------------------------------------------------------------------
# NDJSON IPC Emitter
# ---------------------------------------------------------------------------


def resolve_log_file(
    config: dict[str, Any], override: Optional[str] = None
) -> Optional[Path]:
    raw = override if override is not None else config.get("log_file", "smartdive.log")
    if not raw or str(raw).strip().lower() in ("none", "false", "off"):
        return None
    p = Path(str(raw).strip())
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    return p


def setup_logging(
    config: dict[str, Any],
    *,
    verbose: bool = False,
    log_file_override: Optional[str] = None,
) -> Optional[Path]:
    """Configure stderr + persistent file logging (never logging API keys)."""
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)

    # Keep third-party websocket/http loggers quiet so auth headers are never logged
    for noisy in ("websockets", "websockets.client", "httpx", "httpcore", "google.genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        sh = logging.StreamHandler(sys.stderr)
        sh.setLevel(logging.DEBUG if verbose else logging.INFO)
        sh.setFormatter(fmt)
        root.addHandler(sh)

    log_path = resolve_log_file(config, override=log_file_override)
    if log_path is not None:
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            resolved_str = str(log_path.resolve())
            already = any(
                isinstance(h, logging.FileHandler)
                and getattr(h, "baseFilename", None) == resolved_str
                for h in root.handlers
            )
            if not already:
                fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
                fh.setLevel(logging.DEBUG if verbose else logging.INFO)
                fh.setFormatter(fmt)
                root.addHandler(fh)
            LOGGER.info("=== SmartDive session log started (%s) ===", log_path)
            return log_path
        except Exception as exc:
            LOGGER.warning("Unable to open log file %s: %s", log_path, exc)
    return None


class IPCEmitter:
    """Thread-safe NDJSON event writer on stdout (active in ``--ipc`` mode)."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()

    @staticmethod
    def _log_event(event_type: str, msg: dict[str, Any]) -> None:
        if event_type in ("audio_level", "token_usage"):
            return
        compact = {k: v for k, v in msg.items() if k not in ("type", "ts")}
        LOGGER.info("IPC_OUT [%s] %s", event_type, json.dumps(compact, ensure_ascii=False, default=str))

    def emit(self, event_type: str, **payload: Any) -> None:
        msg: dict[str, Any] = {"type": event_type, "ts": round(time.time(), 3)}
        msg.update(payload)
        self._log_event(event_type, msg)
        if not self.enabled:
            return
        line = json.dumps(msg, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    def emit_dict(self, event: dict[str, Any]) -> None:
        if "ts" not in event:
            event = {**event, "ts": round(time.time(), 3)}
        self._log_event(str(event.get("type") or event.get("event") or "event"), event)
        if not self.enabled:
            return
        line = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()


# ---------------------------------------------------------------------------
# Dry-Run Benchmark Mode
# ---------------------------------------------------------------------------


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def run_dry_run(config: dict[str, Any], duration: float = 5.0) -> int:
    """Run local capture + UIA + delta diff + OpenCV JPEG benchmark without Gemini API."""
    duration = max(0.5, float(duration))
    fps = max(0.2, float(config.get("fps", 2.0)))
    frame_interval = 1.0 / fps

    capturer = ScreenCapturer(prefer_dxgi=True)
    uia_worker = UIAWorkerThread(
        poll_interval_ms=int(config.get("uia_poll_interval_ms", 250))
    )
    engine = DeltaVisionEngine(config)

    capture_ms_list: list[float] = []
    encode_ms_list: list[float] = []
    payload_kb_list: list[float] = []

    uia_worker.start()
    t_start = time.perf_counter()
    try:
        while (time.perf_counter() - t_start) < duration:
            loop_t0 = time.perf_counter()

            cap_t0 = time.perf_counter()
            raw_bgr, dxgi_unchanged = capturer.grab()
            cap_ms = (time.perf_counter() - cap_t0) * 1000.0
            capture_ms_list.append(cap_ms)

            snap = uia_worker.get_snapshot()
            packet = engine.process_frame(
                raw_bgr,
                hwnd=snap.hwnd,
                uia_element_count=snap.uia_element_count,
                dxgi_unchanged=dxgi_unchanged,
            )
            if packet is not None:
                encode_ms_list.append(packet.encode_ms)
                payload_kb_list.append(len(packet.jpeg_bytes) / 1024.0)

            # Drain UIA diffs to simulate live consumption
            _ = uia_worker.drain_diffs()

            elapsed = time.perf_counter() - loop_t0
            sleep_s = frame_interval - elapsed
            if sleep_s > 0:
                time.sleep(min(sleep_s, max(0.0, duration - (time.perf_counter() - t_start))))
    finally:
        uia_worker.stop()
        capturer.close()

    total_elapsed = max(0.001, time.perf_counter() - t_start)
    avg_cap = sum(capture_ms_list) / len(capture_ms_list) if capture_ms_list else 0.0
    p95_cap = _percentile(capture_ms_list, 95.0)
    avg_enc = sum(encode_ms_list) / len(encode_ms_list) if encode_ms_list else 0.0
    p95_enc = _percentile(encode_ms_list, 95.0)
    total_kb = sum(payload_kb_list)
    avg_kb = total_kb / len(payload_kb_list) if payload_kb_list else 0.0
    snap_final = uia_worker.get_snapshot()

    print("=== SmartDive Delta Vision Dry-Run Benchmark ===")
    print(f"Duration          : {total_elapsed:.2f} s ({engine.total_frames} frames, {engine.total_frames / total_elapsed:.2f} FPS)")
    print(f"Capture backend   : {capturer.backend}")
    print(f"UIA active        : {snap_final.uia_available} (elements={snap_final.uia_element_count})")
    print(f"Capture ms        : avg {avg_cap:.2f} ms | p95 {p95_cap:.2f} ms")
    print(f"Encode ms         : avg {avg_enc:.2f} ms | p95 {p95_enc:.2f} ms")
    print(f"Payload KB        : avg {avg_kb:.2f} KB | total {total_kb:.2f} KB")
    print(f"Skipped frames    : {engine.skipped_frames}")
    print(f"Dirty patches     : {engine.patch_count}")
    print(f"I-frames          : {engine.iframe_count}")
    print(f"UIA diffs         : {uia_worker.diff_count}")
    print("================================================")
    return 0


# ---------------------------------------------------------------------------
# Live Streaming Runtime + IPC Controller
# ---------------------------------------------------------------------------


class SmartDiveStreamRunner:
    """Async orchestrator uniting DXGI/OpenCV delta vision, UIA diffs, voice, tools & IPC."""

    def __init__(
        self,
        config: dict[str, Any],
        ipc_mode: bool = False,
    ) -> None:
        self.config = dict(config)
        self.assistant_name = str(self.config.get("assistant_name", "SmartDive"))
        self.ipc_mode = ipc_mode
        self.ipc = IPCEmitter(enabled=ipc_mode)

        self.capturer = ScreenCapturer(prefer_dxgi=True)
        self.uia_worker = UIAWorkerThread(
            poll_interval_ms=int(self.config.get("uia_poll_interval_ms", 250))
        )
        self.vision_engine = DeltaVisionEngine(self.config)
        self.audio_player = AudioOutputPlayer(
            sample_rate=int(self.config.get("output_sample_rate", 24000))
        )

        # Async queues: drop-oldest maxsize=1 for vision frames!
        self.vision_queue: "asyncio.Queue[VisionPacket]" = asyncio.Queue(maxsize=1)
        self.audio_queue: "asyncio.Queue[Any]" = asyncio.Queue(maxsize=8)
        self.text_cmd_queue: "asyncio.Queue[str]" = asyncio.Queue(maxsize=16)

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._shutdown_event = asyncio.Event()
        self._session_wake_event = asyncio.Event()
        self._session_stop_event = asyncio.Event()
        self._session: Any = None
        self._client: Any = None
        self._vision_dropped = 0
        self._voice_active: bool = False
        self._text_session_active: bool = False
        self._last_activity_ts: float = 0.0
        self._seamless_reconnect: bool = False
        self._active_viewport_rect: Optional[tuple[int, int, int, int]] = None
        self._rolling_turns: list[str] = []
        self._escalation_queue: "asyncio.Queue[tuple[dict[str, Any], np.ndarray]]" = asyncio.Queue(maxsize=2)
        self._context_sync_queue: "asyncio.Queue[str]" = asyncio.Queue(maxsize=16)
        self._tool_rounds: int = 0
        self._tool_limit_notified: bool = False
        self._model_speaking: bool = False
        self._model_idle_event = asyncio.Event()
        self._model_idle_event.set()
        self._last_usage_tokens: int = 0

        state_dir = Path(str(self.config.get("state_dir") or "state"))
        if not state_dir.is_absolute():
            state_dir = Path(__file__).resolve().parent / state_dir
        self._state_dir = state_dir
        self._resume_handle_ttl_s: float = max(
            300.0, float(self.config.get("resume_handle_ttl_seconds", 3000.0))
        )
        self._resume_handle_saved_at: float = 0.0
        self._resume_handle: Optional[str] = self._load_resume_handle()

        def _emit_from_voice(event_or_type: Any, payload: Optional[dict[str, Any]] = None) -> None:
            if isinstance(event_or_type, dict):
                self.ipc.emit_dict(event_or_type)
            elif isinstance(event_or_type, str):
                self.ipc.emit(event_or_type, **(payload or {}))

        self._emit_cb: Callable[..., None] = _emit_from_voice
        screen_size = get_primary_screen_size()

        self.adb_driver = (
            ADBDriver(
                adb_path=str(self.config.get("adb_path") or "") or None,
                serial=str(self.config.get("adb_serial") or "") or None,
                log_event=LOGGER.info,
            )
            if HAS_ADB_MODULE and ADBDriver is not None
            else None
        )

        self.action_executor = (
            ActionExecutor(
                emit_event=self._emit_cb,
                screen_size=screen_size,
                normalized_coords=True,
                log_event=LOGGER.info,
                adb_driver=self.adb_driver,
                input_backend_getter=self._get_input_backend,
                viewport_getter=self._get_active_viewport_tuple,
                abort_checker=self._is_action_aborted,
                settle_waiter=self._wait_for_visual_settle,
            )
            if HAS_VOICE_MODULE and ActionExecutor is not None
            else None
        )

        skills_dir = Path(str(self.config.get("skills_dir") or "skills"))
        if not skills_dir.is_absolute():
            skills_dir = Path(__file__).resolve().parent / skills_dir
        self.skill_manager = (
            SkillManager(
                skills_dir=skills_dir,
                api_key=resolve_gemini_api_key(),
                capture_fn=self._grab_raw_bgr_sync,
                click_fn=(
                    self.action_executor.run_click_raw_pixels
                    if self.action_executor is not None
                    else (lambda _x, _y, _b="left": {"ok": False})
                ),
                drag_fn=(
                    self.action_executor.run_drag_raw_pixels
                    if self.action_executor is not None
                    else (lambda _x1, _y1, _x2, _y2, _d=200: {"ok": False})
                ),
                emit_event=self._emit_cb,
                on_escalate=self._on_skill_escalation,
                on_context_update=self._on_skill_context_update,
                adb_driver=self.adb_driver,
                input_backend=str(self.config.get("input_backend") or "windows"),
            )
            if HAS_SKILLS_MODULE and SkillManager is not None
            else None
        )
        if self.action_executor is not None and self.skill_manager is not None:
            self.action_executor.skill_handler = self.skill_manager.handle_tool

        self.wake_gate = (
            LocalWakeGate(
                assistant_name=self.assistant_name,
                silence_sleep_seconds=float(
                    self.config.get("silence_sleep_seconds", 15.0)
                ),
                sample_rate=int(self.config.get("sample_rate", 16000)),
                emit_event=self._emit_cb,
                on_state_change=self._on_wake_gate_state_change,
            )
            if HAS_VOICE_MODULE and LocalWakeGate is not None
            else None
        )
        self.voice_streamer = (
            VoiceStreamer(
                self.config,
                self.wake_gate,
                emit_event=self._emit_cb,
            )
            if HAS_VOICE_MODULE and VoiceStreamer is not None and self.wake_gate is not None
            else None
        )

    def _get_input_backend(self) -> str:
        if self.skill_manager is not None:
            return self.skill_manager.input_backend
        return str(self.config.get("input_backend") or "windows").strip().lower()

    def _should_suppress_windows_uia(self) -> bool:
        """True in ADB mode or when cropped to an emulator viewport (prevents desktop UIA leaks)."""
        return (
            self._get_input_backend() == "adb"
            or self._active_viewport_rect is not None
        )

    def _execute_full_stop(self, reason: str = "stop") -> None:
        """Unified full stop across spoken stop, typed stop, and IPC stop/Esc."""
        self.audio_player.flush()
        self._voice_active = False
        self._text_session_active = False
        self._seamless_reconnect = False
        self._tool_rounds = 0
        self._tool_limit_notified = False
        self._drain_queue(self.text_cmd_queue)
        if self.skill_manager is not None:
            self.skill_manager.abort_all(reason)
        if self.wake_gate is not None:
            self.wake_gate.deactivate(reason=reason)
        else:
            self.ipc.emit(
                "voice_state",
                state="standby",
                live=False,
                reason=reason,
                assistant_name=self.assistant_name,
            )
        self.ipc.emit("pointer_dock", reason=reason)
        self._request_session_stop()

    def _on_skill_context_update(self, summary_line: str) -> None:
        """Push mid-session skill/memory/character updates into the live session."""
        loop = self._loop
        if loop is None or not loop.is_running():
            return

        def _enqueue() -> None:
            put_drop_oldest(self._context_sync_queue, summary_line)

        loop.call_soon_threadsafe(_enqueue)

    def _get_active_viewport_tuple(self) -> Optional[tuple[int, int, int, int]]:
        return self._active_viewport_rect

    def _is_action_aborted(self) -> bool:
        return self._session_stop_event.is_set() or self._shutdown_event.is_set()

    def _grab_raw_bgr_sync(self) -> Optional[np.ndarray]:
        frame, _ = self.capturer.grab()
        return frame

    def _capture_active_frame_sync(self) -> tuple[np.ndarray, bool, bool]:
        """Capture either ADB framebuffer, LDPlayer cropped RenderWindow, or full desktop.

        Returns `(frame_bgr, dxgi_unchanged, is_cropped_viewport)`.
        """
        if (
            self._get_input_backend() == "adb"
            and self.adb_driver is not None
            and self.adb_driver.is_available()
        ):
            adb_frame = self.adb_driver.capture_frame()
            if adb_frame is not None and adb_frame.size > 0:
                self._active_viewport_rect = None
                return adb_frame, False, True

        raw_bgr, dxgi_unchanged = self.capturer.grab()
        # Automatically crop to LDPlayer's inner Android viewport when LDPlayer is foreground
        if (
            HAS_SKILLS_MODULE
            and TargetWindowFinder is not None
            and crop_frame_to_viewport is not None
        ):
            vp = TargetWindowFinder.get_foreground_viewport()
            if vp is not None and (
                "ldplayer" in vp.title.lower()
                or vp.process_name.lower() == "dnplayer.exe"
                or vp.child_hwnd != 0
            ):
                cropped = crop_frame_to_viewport(raw_bgr, vp)
                if cropped is not None and cropped.size > 0:
                    self._active_viewport_rect = (vp.left, vp.top, vp.width, vp.height)
                    return cropped, dxgi_unchanged, True
        self._active_viewport_rect = None
        return raw_bgr, dxgi_unchanged, False

    def _wait_for_visual_settle(self, max_seconds: float) -> dict[str, Any]:
        """Wait until consecutive frames settle (< 1.5% diff) or `max_seconds` elapses."""
        t0 = time.monotonic()
        deadline = t0 + max(0.2, min(15.0, float(max_seconds)))
        prev_gray: Optional[np.ndarray] = None
        settled_streak = 0
        while time.monotonic() < deadline:
            if self._is_action_aborted():
                return {"ok": False, "action": "wait", "aborted": True}
            frame, _, _ = self._capture_active_frame_sync()
            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                ratio = float(np.count_nonzero(cv2.absdiff(gray, prev_gray) > 16)) / float(gray.size)
                if ratio < 0.015:
                    settled_streak += 1
                    if settled_streak >= 2:
                        return {
                            "ok": True,
                            "action": "wait",
                            "settled": True,
                            "waited_s": round(time.monotonic() - t0, 2),
                        }
                else:
                    settled_streak = 0
            prev_gray = gray
            time.sleep(0.18)
        return {
            "ok": True,
            "action": "wait",
            "settled": False,
            "waited_s": round(time.monotonic() - t0, 2),
        }

    def _resume_handle_file(self) -> Path:
        return self._state_dir / "session_handle.json"

    def _load_resume_handle(self) -> Optional[str]:
        p = self._resume_handle_file()
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            saved_at = float(data.get("saved_at", 0.0))
            if (time.time() - saved_at) > self._resume_handle_ttl_s:
                return None
            handle = str(data.get("handle") or "").strip()
            if handle:
                self._resume_handle_saved_at = saved_at
            return handle or None
        except Exception:
            return None

    def _get_valid_resume_handle(self) -> Optional[str]:
        """Re-check in-memory resume handle age before every connect (default 50 min TTL)."""
        if not self._resume_handle:
            return None
        if self._resume_handle_saved_at > 0 and (
            time.time() - self._resume_handle_saved_at
        ) > self._resume_handle_ttl_s:
            self._save_resume_handle(None)
            return None
        return self._resume_handle

    def _save_resume_handle(self, handle: Optional[str]) -> None:
        self._resume_handle = (handle or "").strip() or None
        self._resume_handle_saved_at = time.time() if self._resume_handle else 0.0
        p = self._resume_handle_file()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            if self._resume_handle:
                p.write_text(
                    json.dumps(
                        {"handle": self._resume_handle, "saved_at": self._resume_handle_saved_at}
                    ),
                    encoding="utf-8",
                )
            elif p.is_file():
                p.unlink()
        except Exception:
            pass

    def _append_rolling_summary(self, role: str, text: str) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        entry = f"{role}: {clean[:180]}"
        if self._rolling_turns and self._rolling_turns[-1].startswith(f"{role}: "):
            prev = self._rolling_turns[-1][len(role) + 2 :]
            if clean not in prev:
                merged = f"{prev} {clean}".strip()[-240:]
                self._rolling_turns[-1] = f"{role}: {merged}"
                return
        self._rolling_turns.append(entry)
        if len(self._rolling_turns) > 14:
            self._rolling_turns = self._rolling_turns[-14:]

    def _get_pinned_memory_context(self) -> str:
        rolling = "\n".join(self._rolling_turns[-10:])
        if self.skill_manager is None:
            return f"[RECENT CONVERSATION SUMMARY]\n{rolling}" if rolling else ""
        _, title = get_foreground_window_info()
        proc_name = ""
        if TargetWindowFinder is not None:
            vp = TargetWindowFinder.get_foreground_viewport()
            if vp is not None:
                title = vp.title or title
                proc_name = vp.process_name
        return self.skill_manager.store.build_pinned_context(
            window_title=title,
            process_name=proc_name,
            rolling_summary=rolling,
            active_character=self.skill_manager.active_character,
        )

    def _on_skill_escalation(self, status: dict[str, Any], frame_bgr: np.ndarray) -> None:
        """Called by Tier-1 SkillRunner when an unknown screen stalls the local grind."""
        loop = self._loop
        if loop is None or not loop.is_running():
            return

        def _enqueue() -> None:
            put_drop_oldest(self._escalation_queue, (status, frame_bgr))
            if not self._is_session_wanted():
                self._text_session_active = True
                self._last_activity_ts = time.monotonic()
                self._request_session_wake()

        loop.call_soon_threadsafe(_enqueue)

    @staticmethod
    def _drain_queue(q: "asyncio.Queue[Any]") -> None:
        while True:
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                break

    def _is_voice_active(self) -> bool:
        if self.wake_gate is not None:
            return bool(self.wake_gate.is_active)
        return self._voice_active

    def _normalize_voice_mode(self, mode: Any) -> str:
        raw = str(mode or "").strip().lower()
        if raw in ("conversation", "continuous", "chat", "convo"):
            return "conversation"
        return "one_shot"

    def _get_voice_mode(self) -> str:
        if self.wake_gate is not None:
            return getattr(self.wake_gate, "voice_mode", "one_shot")
        return getattr(self, "_voice_mode", "one_shot")

    def _is_session_wanted(self) -> bool:
        return (
            self._is_voice_active()
            or self._text_session_active
            or not self.text_cmd_queue.empty()
        )

    def _request_session_wake(self) -> None:
        self._session_stop_event.clear()
        self._session_wake_event.set()

    def _request_session_stop(self) -> None:
        self._session_wake_event.clear()
        self._session_stop_event.set()

    def _handle_wake_gate_transition(self, new_state: str, reason: str) -> None:
        if new_state == "listening":
            self._voice_active = True
            self._last_activity_ts = time.monotonic()
            self._request_session_wake()
        else:
            self._voice_active = False
            if reason in (
                "spoken_stop",
                "stop",
                "stop_phrase",
                "stop_voice",
                "toggle_voice",
                "silence_timeout",
                "one_shot_complete",
            ):
                self._text_session_active = False
                self.audio_player.flush()
                self._request_session_stop()
            elif not self._text_session_active:
                self._request_session_stop()

    def _on_wake_gate_state_change(self, new_state: str, reason: str) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                self._handle_wake_gate_transition(new_state, reason)
            else:
                loop.call_soon_threadsafe(
                    self._handle_wake_gate_transition, new_state, reason
                )
        else:
            self._handle_wake_gate_transition(new_state, reason)

    def request_shutdown(self) -> None:
        self._shutdown_event.set()
        self._session_stop_event.set()
        self._session_wake_event.set()

    async def _standby_audio_loop(self, stop_event: asyncio.Event) -> None:
        """Consume local mic chunks in zero-API-cost standby (wake-word & silence timer only)."""
        if self.wake_gate is None:
            return
        while not stop_event.is_set() and not self._shutdown_event.is_set():
            try:
                item = await asyncio.wait_for(self.audio_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            if item is None:
                break
            pcm_bytes, rms = item
            self.wake_gate.process_audio_chunk(pcm_bytes, rms)

    async def _capture_loop(self, session_stop: asyncio.Event) -> None:
        fps = max(0.2, float(self.config.get("fps", 1.0)))
        interval = 1.0 / fps
        while not session_stop.is_set() and not self._shutdown_event.is_set():
            t0 = time.perf_counter()
            if (
                self.skill_manager is not None
                and self.skill_manager.should_suppress_live_vision()
            ):
                # 0 live vision tokens during Teach Mode and Tier-1 local grind
                try:
                    await asyncio.wait_for(session_stop.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
                continue
            try:
                raw_bgr, dxgi_unchanged, is_cropped = await asyncio.to_thread(
                    self._capture_active_frame_sync
                )
                snap = self.uia_worker.get_snapshot()
                packet = await asyncio.to_thread(
                    self.vision_engine.process_frame,
                    raw_bgr,
                    hwnd=snap.hwnd,
                    uia_element_count=snap.uia_element_count,
                    dxgi_unchanged=dxgi_unchanged,
                    cropped_viewport=is_cropped,
                )
                if packet is not None:
                    dropped = put_drop_oldest(self.vision_queue, packet)
                    if dropped:
                        self._vision_dropped += 1
            except Exception as exc:
                LOGGER.warning("Capture/diff error: %s", exc)
                self.ipc.emit("error", source="capture", message=str(exc))

            elapsed = time.perf_counter() - t0
            wait_s = max(0.01, interval - elapsed)
            try:
                await asyncio.wait_for(session_stop.wait(), timeout=wait_s)
            except asyncio.TimeoutError:
                pass

    async def _capture_fresh_iframe(self, reason: str = "command_frame") -> VisionPacket:
        raw_bgr, _, is_cropped = await asyncio.to_thread(self._capture_active_frame_sync)
        snap = self.uia_worker.get_snapshot()
        return await asyncio.to_thread(
            self.vision_engine.encode_full_frame,
            raw_bgr,
            hwnd=snap.hwnd,
            reason=reason,
            cropped_viewport=is_cropped,
        )

    async def _vision_sender_loop(
        self, session: Any, session_stop: asyncio.Event
    ) -> None:
        while not session_stop.is_set() and not self._shutdown_event.is_set():
            try:
                packet = await asyncio.wait_for(self.vision_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue

            if (
                self.skill_manager is not None
                and self.skill_manager.should_suppress_live_vision()
            ):
                continue

            try:
                LOGGER.info(
                    "SEND_VISION kind=%s reason=%s kb=%.1f patch=%s",
                    packet.kind,
                    packet.reason,
                    len(packet.jpeg_bytes) / 1024.0,
                    packet.patch_tag or "full",
                )
                await session.send_realtime_input(
                    video=genai_types.Blob(
                        data=packet.jpeg_bytes, mime_type="image/jpeg"
                    )
                )
                tag = packet.patch_tag
                if tag:
                    await session.send_client_content(
                        turns=genai_types.Content(
                            role="user", parts=[genai_types.Part(text=tag)]
                        ),
                        turn_complete=False,
                    )
            except Exception as exc:
                LOGGER.warning("Failed sending vision packet (%s): %s", packet.kind, exc)
                self.ipc.emit("error", source="vision_send", message=str(exc))

    async def _uia_sender_loop(
        self, session: Any, session_stop: asyncio.Event
    ) -> None:
        poll_s = max(0.05, float(self.config.get("uia_poll_interval_ms", 250)) / 1000.0)
        while not session_stop.is_set() and not self._shutdown_event.is_set():
            diffs = self.uia_worker.drain_diffs()
            snap = self.uia_worker.get_snapshot()
            # Guard None uia_element_count (prevents TypeError crash when UIA is unavailable)
            # and suppress desktop UIA in ADB mode, cropped emulator viewports, or active local grind.
            suppress = (
                self._should_suppress_windows_uia()
                or (snap.uia_element_count is not None and snap.uia_element_count < 3)
                or (
                    self.skill_manager is not None
                    and self.skill_manager.should_suppress_live_vision()
                )
            )
            if diffs and not suppress:
                combined = "\n".join(diffs)
                try:
                    LOGGER.debug("SEND_UIA chars=%d preview=%s", len(combined), combined[:160].replace("\n", " | "))
                    await session.send_client_content(
                        turns=genai_types.Content(
                            role="user", parts=[genai_types.Part(text=combined)]
                        ),
                        turn_complete=False,
                    )
                except Exception as exc:
                    LOGGER.warning("Failed sending UIA diff: %s", exc)
            try:
                await asyncio.wait_for(session_stop.wait(), timeout=poll_s)
            except asyncio.TimeoutError:
                pass

    async def _context_sync_loop(
        self, session: Any, session_stop: asyncio.Event
    ) -> None:
        """Push mid-session memory/skill/character updates into Gemini Live without interrupting."""
        while not session_stop.is_set() and not self._shutdown_event.is_set():
            try:
                note = await asyncio.wait_for(self._context_sync_queue.get(), timeout=0.4)
            except asyncio.TimeoutError:
                continue
            if not note:
                continue
            try:
                await session.send_client_content(
                    turns=genai_types.Content(
                        role="user", parts=[genai_types.Part(text=note)]
                    ),
                    turn_complete=False,
                )
            except Exception as exc:
                LOGGER.warning("Failed sending mid-session context sync: %s", exc)

    async def _escalation_sender_loop(
        self, session: Any, session_stop: asyncio.Event
    ) -> None:
        """Send a single compact cropped frame to Gemini Coach when Tier-1 SkillRunner stalls."""
        while not session_stop.is_set() and not self._shutdown_event.is_set():
            try:
                status, frame_bgr = await asyncio.wait_for(
                    self._escalation_queue.get(), timeout=0.35
                )
            except asyncio.TimeoutError:
                continue
            try:
                # Wait briefly if assistant is currently mid-sentence so we don't barge in
                if self._model_speaking:
                    try:
                        await asyncio.wait_for(self._model_idle_event.wait(), timeout=3.0)
                    except asyncio.TimeoutError:
                        pass
                # Compact 512px Q55 JPEG for minimal token cost
                h, w = frame_bgr.shape[:2]
                if max(w, h) > 512:
                    scale = 512.0 / float(max(w, h))
                    frame_bgr = cv2.resize(
                        frame_bgr,
                        (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 55])
                if not ok:
                    continue
                prompt = (
                    f"[SKILL ESCALATION] Skill '{status.get('skill_id')}' paused after "
                    f"{status.get('cycles')} cycles ({status.get('last_action')}). "
                    "Inspect this cropped game screen. If it is a purchase/store prompt or any "
                    "verification/CAPTCHA/anti-bot check, DO NOT click it — alert the user immediately "
                    "so they can handle it manually. If it is a benign game popup (like Daily Bonus/OK), "
                    "ALWAYS call `patch_skill` BEFORE clicking so the template captures the popup itself, "
                    "then click it once, then call `control_skill(action='resume')`."
                )
                LOGGER.info("SEND_ESCALATION skill=%s kb=%.1f", status.get("skill_id"), len(buf) / 1024.0)
                await session.send_client_content(
                    turns=genai_types.Content(
                        role="user",
                        parts=[
                            genai_types.Part(
                                inline_data=genai_types.Blob(
                                    data=buf.tobytes(), mime_type="image/jpeg"
                                )
                            ),
                            genai_types.Part(text=prompt),
                        ],
                    ),
                    turn_complete=True,
                )
            except Exception as exc:
                LOGGER.warning("Failed sending skill escalation: %s", exc)

    async def _text_command_sender_loop(
        self, session: Any, session_stop: asyncio.Event
    ) -> None:
        while not session_stop.is_set() and not self._shutdown_event.is_set():
            try:
                text = await asyncio.wait_for(self.text_cmd_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            try:
                self._last_activity_ts = time.monotonic()
                self._tool_rounds = 0
                self._tool_limit_notified = False
                packet = await self._capture_fresh_iframe(reason="text_command")
                ctx = (
                    ""
                    if self._should_suppress_windows_uia()
                    else self.uia_worker.get_context_summary()
                )
                prompt_text = f"{ctx}\nUser request: {text}" if ctx else text
                LOGGER.info(
                    "SEND_TEXT_TURN text=%r frame_kb=%.1f ctx_chars=%d",
                    text,
                    len(packet.jpeg_bytes) / 1024.0,
                    len(ctx),
                )
                await session.send_client_content(
                    turns=genai_types.Content(
                        role="user",
                        parts=[
                            genai_types.Part(
                                inline_data=genai_types.Blob(
                                    data=packet.jpeg_bytes, mime_type="image/jpeg"
                                )
                            ),
                            genai_types.Part(text=prompt_text),
                        ],
                    ),
                    turn_complete=True,
                )
            except Exception as exc:
                LOGGER.warning("Failed sending text command: %s", exc)
                self.ipc.emit("error", source="text_command", message=str(exc))

    async def _session_idle_watchdog(self, session_stop: asyncio.Event) -> None:
        """Close text-only sessions after silence_sleep_seconds of inactivity to restore 0 API cost."""
        sleep_s = max(1.0, float(self.config.get("silence_sleep_seconds", 15.0)))
        while not session_stop.is_set() and not self._shutdown_event.is_set():
            try:
                await asyncio.wait_for(session_stop.wait(), timeout=0.5)
                break
            except asyncio.TimeoutError:
                pass
            if self._is_voice_active():
                # Voice sessions are governed by LocalWakeGate's silence timer & stop phrases
                self._last_activity_ts = time.monotonic()
                continue
            if self._text_session_active and self.text_cmd_queue.empty():
                if (time.monotonic() - self._last_activity_ts) >= sleep_s:
                    self._text_session_active = False
                    self._request_session_stop()
                    break

    async def _receive_loop(
        self, session: Any, session_stop: asyncio.Event
    ) -> None:
        """Read turns continuously from Gemini Live with resumption, usage telemetry & non-interrupting follow-ups."""
        pending_tool_followup = False
        deferred_post_action_text: Optional[str] = None
        self._tool_rounds = 0
        self._tool_limit_notified = False
        self._model_speaking = False
        self._model_idle_event.set()
        max_tool_rounds = max(8, int(self.config.get("max_tool_rounds", 40)))
        trigger_tokens = int(self.config.get("compression_trigger_tokens", 24000))

        while not session_stop.is_set() and not self._shutdown_event.is_set():
            got_any = False
            should_exit = False
            async for msg in session.receive():
                got_any = True
                if session_stop.is_set() or self._shutdown_event.is_set():
                    should_exit = True
                    break

                self._last_activity_ts = time.monotonic()

                # Persist Gemini Live session resumption handles for seamless reconnects
                resumption_upd = getattr(msg, "session_resumption_update", None)
                if resumption_upd is not None:
                    new_handle = getattr(resumption_upd, "new_handle", None)
                    if new_handle and getattr(resumption_upd, "resumable", True):
                        self._save_resume_handle(str(new_handle))

                # Handle server GoAway gracefully without dropping Conversation Mode
                go_away = getattr(msg, "go_away", None)
                if go_away is not None:
                    LOGGER.info(
                        "Received Gemini Live GoAway (time_left=%s); scheduling seamless reconnect.",
                        getattr(go_away, "time_left", None),
                    )
                    if self._is_voice_active() and self._get_voice_mode() == "conversation":
                        self._seamless_reconnect = True
                        self._request_session_stop()
                        should_exit = True
                        break

                # Log token usage at INFO and emit token_usage IPC event for visibility
                usage = getattr(msg, "usage_metadata", None)
                if usage is not None:
                    total_tok = getattr(usage, "total_token_count", None)
                    prompt_tok = getattr(usage, "prompt_token_count", None)
                    resp_tok = getattr(usage, "response_token_count", None)
                    cached_tok = getattr(usage, "cached_content_token_count", None)
                    if total_tok is not None:
                        total_int = int(total_tok)
                        LOGGER.info(
                            "LIVE_USAGE total=%d prompt=%s response=%s cached=%s",
                            total_int,
                            prompt_tok,
                            resp_tok,
                            cached_tok,
                        )
                        self.ipc.emit(
                            "token_usage",
                            total_tokens=total_int,
                            prompt_tokens=int(prompt_tok) if prompt_tok is not None else 0,
                            response_tokens=int(resp_tok) if resp_tok is not None else 0,
                            cached_tokens=int(cached_tok) if cached_tok is not None else 0,
                            trigger_tokens=trigger_tokens,
                        )
                        # If sliding-window compression dropped tokens, re-push compact pinned refresh
                        if self._last_usage_tokens >= 18000 and total_int < (self._last_usage_tokens - 4000):
                            pinned_refresh = self._get_pinned_memory_context()
                            if pinned_refresh:
                                put_drop_oldest(
                                    self._context_sync_queue,
                                    f"[PINNED REFRESH]\n{pinned_refresh[:900]}",
                                )
                        self._last_usage_tokens = total_int

                # Respect server-side tool call cancellations on interruption
                tool_cancel = getattr(msg, "tool_call_cancellation", None)
                if tool_cancel is not None:
                    pending_tool_followup = False
                    deferred_post_action_text = None
                    LOGGER.info("Tool call cancelled by server/interruption.")

                # Tool calls -> delegate to ActionExecutor (non-blocking)
                tool_call = getattr(msg, "tool_call", None)
                if tool_call is not None and self.action_executor is not None:
                    called_names = [
                        str(getattr(c, "name", "") or "")
                        for c in (getattr(tool_call, "function_calls", None) or [])
                    ]
                    needs_visual_followup = any(
                        n in VISUAL_ACTION_TOOLS for n in called_names
                    )
                    if needs_visual_followup:
                        self._tool_rounds += 1
                    try:
                        responses = await self.action_executor.handle_tool_calls(
                            session, tool_call
                        )
                    except Exception as exc:
                        LOGGER.error("Tool execution error: %s", exc)
                        self.ipc.emit("error", source="tool_call", message=str(exc))
                        responses = []

                    # Explicit notice when max_tool_rounds is reached (never silently freeze!)
                    if (
                        responses
                        and needs_visual_followup
                        and self._tool_rounds > max_tool_rounds
                        and not self._tool_limit_notified
                        and not session_stop.is_set()
                        and not self._shutdown_event.is_set()
                    ):
                        self._tool_limit_notified = True
                        pending_tool_followup = True
                        LOGGER.warning(
                            "Reached max_tool_rounds=%d; pausing autonomous loop.",
                            max_tool_rounds,
                        )
                        self.ipc.emit(
                            "status",
                            message=f"Paused after {max_tool_rounds} automatic actions — say continue to resume.",
                        )
                        limit_prompt = (
                            f"You reached the safety limit of {max_tool_rounds} automatic actions without user input. "
                            "Stop calling tools, briefly summarize progress, and ask the user whether to continue."
                        )
                        if self._model_speaking:
                            deferred_post_action_text = limit_prompt
                        else:
                            await session.send_client_content(
                                turns=genai_types.Content(
                                    role="user",
                                    parts=[genai_types.Part(text=limit_prompt)],
                                ),
                                turn_complete=True,
                            )
                    # Send ONE settled post-action screenshot only after visual desktop/game actions
                    elif (
                        responses
                        and needs_visual_followup
                        and self._tool_rounds <= max_tool_rounds
                        and not session_stop.is_set()
                        and not self._shutdown_event.is_set()
                        and not (
                            self.skill_manager is not None
                            and self.skill_manager.should_suppress_live_vision()
                        )
                    ):
                        pending_tool_followup = True
                        try:
                            if "wait" not in called_names and "observe_screen" not in called_names:
                                await asyncio.to_thread(self._wait_for_visual_settle, 0.9)
                            if not session_stop.is_set() and not self._shutdown_event.is_set():
                                post_pkt = await self._capture_fresh_iframe(
                                    reason="post_action"
                                )
                                post_ctx = (
                                    ""
                                    if self._should_suppress_windows_uia()
                                    else self.uia_worker.get_context_summary()
                                )
                                followup = (
                                    "Updated screen after that action. "
                                    "Continue taking the next step immediately if the user's goal "
                                    "or gameplay is still ongoing; only speak a brief summary once done or blocked."
                                )
                                if post_ctx:
                                    followup = f"{post_ctx}\n{followup}"
                                LOGGER.info(
                                    "SEND_POST_ACTION_TURN round=%d frame_kb=%.1f deferred=%s",
                                    self._tool_rounds,
                                    len(post_pkt.jpeg_bytes) / 1024.0,
                                    self._model_speaking,
                                )
                                # Always stream the fresh frame via realtime video (NEVER interrupts speech!)
                                await session.send_realtime_input(
                                    video=genai_types.Blob(
                                        data=post_pkt.jpeg_bytes,
                                        mime_type="image/jpeg",
                                    )
                                )
                                if self._model_speaking:
                                    # Defer turn_complete=True until assistant finishes speaking so sentences never chop!
                                    deferred_post_action_text = followup
                                else:
                                    await session.send_client_content(
                                        turns=genai_types.Content(
                                            role="user",
                                            parts=[genai_types.Part(text=followup)],
                                        ),
                                        turn_complete=True,
                                    )
                        except Exception as exc:
                            pending_tool_followup = False
                            LOGGER.warning("Post-action frame follow-up failed: %s", exc)

                server_content = getattr(msg, "server_content", None)
                if server_content is None:
                    continue

                if getattr(server_content, "interrupted", False):
                    pending_tool_followup = False
                    deferred_post_action_text = None
                    self._tool_rounds = 0
                    self._tool_limit_notified = False
                    self._model_speaking = False
                    self._model_idle_event.set()
                    self.audio_player.flush()

                # Input transcription (user speech)
                in_tr = getattr(server_content, "input_transcription", None)
                if in_tr is not None and getattr(in_tr, "text", None):
                    user_text = str(in_tr.text).strip()
                    if user_text:
                        self._tool_rounds = 0
                        self._tool_limit_notified = False
                        self._append_rolling_summary("user", user_text)
                        if self.skill_manager is not None:
                            self.skill_manager.on_user_transcript(user_text)
                        self.ipc.emit(
                            "transcript",
                            role="user",
                            text=user_text,
                            final=bool(getattr(in_tr, "finished", False)),
                        )
                        if self.wake_gate is not None:
                            try:
                                self.wake_gate.process_transcript(user_text)
                            except Exception:
                                pass
                        if is_stop_phrase(user_text, self.assistant_name):
                            self._execute_full_stop("spoken_stop")
                            should_exit = True
                            break

                # Output transcription (assistant speech)
                out_tr = getattr(server_content, "output_transcription", None)
                if out_tr is not None and getattr(out_tr, "text", None):
                    model_text = str(out_tr.text).strip()
                    if model_text:
                        self._model_speaking = True
                        self._model_idle_event.clear()
                        self._append_rolling_summary("assistant", model_text)
                        self.ipc.emit(
                            "transcript",
                            role="assistant",
                            text=model_text,
                            final=bool(getattr(out_tr, "finished", False)),
                        )

                # Model turn parts (audio PCM + optional text)
                model_turn = getattr(server_content, "model_turn", None)
                if model_turn is not None and getattr(model_turn, "parts", None):
                    for part in model_turn.parts:
                        text = getattr(part, "text", None)
                        if text:
                            self._model_speaking = True
                            self._model_idle_event.clear()
                            self.ipc.emit(
                                "transcript",
                                role="assistant",
                                text=str(text),
                                final=False,
                            )
                        inline = getattr(part, "inline_data", None)
                        if inline is not None:
                            mime = str(getattr(inline, "mime_type", "") or "").lower()
                            data = getattr(inline, "data", None)
                            if data and mime.startswith("audio/pcm"):
                                self._model_speaking = True
                                self._model_idle_event.clear()
                                self.audio_player.write(bytes(data))

                # On turn_complete: flush any deferred post-action prompt cleanly,
                # or drain audio before closing in one_shot mode.
                if getattr(server_content, "turn_complete", False):
                    self._model_speaking = False
                    self._model_idle_event.set()
                    if deferred_post_action_text:
                        next_prompt = deferred_post_action_text
                        deferred_post_action_text = None
                        pending_tool_followup = True
                        try:
                            await session.send_client_content(
                                turns=genai_types.Content(
                                    role="user",
                                    parts=[genai_types.Part(text=next_prompt)],
                                ),
                                turn_complete=True,
                            )
                        except Exception as exc:
                            pending_tool_followup = False
                            LOGGER.warning("Deferred post-action turn failed: %s", exc)
                        continue
                    if pending_tool_followup:
                        pending_tool_followup = False
                        continue
                    if (
                        self._is_voice_active()
                        and self._get_voice_mode() == "one_shot"
                        and tool_call is None
                    ):
                        await self.audio_player.wait_until_drained(
                            timeout_s=6.0, stop_event=session_stop
                        )
                        self._voice_active = False
                        if self.wake_gate is not None:
                            self.wake_gate.deactivate(reason="one_shot_complete")
                        else:
                            self.ipc.emit(
                                "voice_state",
                                state="standby",
                                live=False,
                                mode="one_shot",
                                reason="one_shot_complete",
                                assistant_name=self.assistant_name,
                            )
                        self._request_session_stop()
                        should_exit = True
                        break

            if should_exit or not got_any:
                break

    async def _handle_ipc_command(self, cmd: dict[str, Any]) -> None:
        action = str(cmd.get("type") or cmd.get("cmd") or "").strip().lower()
        if not action:
            return
        if action != "ping":
            LOGGER.info("IPC_IN [%s] %s", action, json.dumps(cmd, ensure_ascii=False, default=str))

        if action == "ping":
            self.ipc.emit("pong", id=cmd.get("id"))
        elif action == "toggle_voice":
            if self._is_voice_active():
                self.audio_player.flush()
                self._voice_active = False
                if self.wake_gate is not None:
                    self.wake_gate.deactivate(reason="toggle_voice")
                else:
                    self.ipc.emit(
                        "voice_state",
                        state="standby",
                        live=False,
                        mode=self._get_voice_mode(),
                        reason="toggle_voice",
                        assistant_name=self.assistant_name,
                    )
                self._request_session_stop()
            else:
                mode = self._normalize_voice_mode(cmd.get("mode"))
                self._voice_mode = mode
                self._voice_active = True
                self._last_activity_ts = time.monotonic()
                if self.wake_gate is not None:
                    self.wake_gate.activate(bypass_wake=True, mode=mode)
                else:
                    self.ipc.emit(
                        "voice_state",
                        state="listening",
                        live=True,
                        mode=mode,
                        bypass=True,
                        assistant_name=self.assistant_name,
                    )
                self._request_session_wake()
        elif action == "start_voice":
            mode = self._normalize_voice_mode(cmd.get("mode"))
            self._voice_mode = mode
            self._voice_active = True
            self._last_activity_ts = time.monotonic()
            if self.wake_gate is not None:
                self.wake_gate.activate(bypass_wake=True, mode=mode)
            else:
                self.ipc.emit(
                    "voice_state",
                    state="listening",
                    live=True,
                    mode=mode,
                    bypass=True,
                    assistant_name=self.assistant_name,
                )
            self._request_session_wake()
        elif action == "stop_voice":
            self.audio_player.flush()
            self._voice_active = False
            if self.wake_gate is not None:
                self.wake_gate.deactivate(reason="stop_voice")
            else:
                self.ipc.emit(
                    "voice_state",
                    state="standby",
                    live=False,
                    reason="stop_voice",
                    assistant_name=self.assistant_name,
                )
            self._request_session_stop()
        elif action == "pause_voice":
            self.audio_player.flush()
            self._voice_active = False
            if self.wake_gate is not None:
                self.wake_gate.pause()
            else:
                self.ipc.emit(
                    "voice_state",
                    state="paused",
                    live=False,
                    assistant_name=self.assistant_name,
                )
            if not self._text_session_active:
                self._request_session_stop()
        elif action in ("text_command", "command"):
            text = str(cmd.get("text") or "").strip()
            if text:
                if is_stop_phrase(text, self.assistant_name):
                    self._execute_full_stop("stop_phrase")
                else:
                    self.ipc.emit("transcript", role="user", text=text, final=True)
                    put_drop_oldest(self.text_cmd_queue, text)
                    self._text_session_active = True
                    self._last_activity_ts = time.monotonic()
                    self._request_session_wake()
        elif action == "stop":
            self._execute_full_stop("ipc_stop")
            self.ipc.emit(
                "status", message="Stopped active response, skill runner, and docked pointer"
            )
        elif action in ("stop_skill", "pause_skill", "resume_skill"):
            if self.skill_manager is not None:
                sub = action.split("_", 1)[0]
                res = self.skill_manager.control_skill(
                    sub,
                    reason=f"ipc_{action}",
                    reset_escalations=(action == "resume_skill"),
                )
                self.ipc.emit("skill_state", **res)
        elif action == "list_skills":
            if self.skill_manager is not None:
                self.ipc.emit(
                    "skills_list",
                    profile_hash=self.skill_manager.store.profile_hash,
                    skills=self.skill_manager.store.list_skills(),
                )
        elif action == "set_input_backend":
            if self.skill_manager is not None:
                res = self.skill_manager.set_input_backend(str(cmd.get("backend") or "windows"))
                self.ipc.emit("status", message=json.dumps(res))
        elif action == "reload_key":
            self._client = None
            new_key = resolve_gemini_api_key()
            if self.skill_manager is not None:
                self.skill_manager.set_api_key(new_key)
            has_key = new_key is not None
            self.ipc.emit(
                "status",
                message="Gemini API key reloaded" if has_key else "Waiting for Gemini API key",
            )
        elif action == "set_name":
            new_name = str(cmd.get("name") or "").strip()
            if new_name:
                self.assistant_name = new_name
                self.config["assistant_name"] = new_name
                if self.wake_gate is not None:
                    self.wake_gate.set_assistant_name(new_name)
                self.ipc.emit(
                    "status",
                    message=f"Assistant name updated to {new_name}",
                    assistant_name=new_name,
                    name=new_name,
                )
        elif action == "shutdown":
            if self.skill_manager is not None:
                self.skill_manager.abort_all("shutdown")
            self.ipc.emit("status", message="Shutting down SmartDive")
            self.request_shutdown()
        else:
            self.ipc.emit("error", source="ipc", message=f"Unknown command: {action}")

    async def _stdin_ipc_loop(self) -> None:
        loop = asyncio.get_running_loop()

        def _reader() -> None:
            for raw_line in sys.stdin:
                if self._shutdown_event.is_set():
                    break
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        asyncio.run_coroutine_threadsafe(
                            self._handle_ipc_command(obj), loop
                        )
                except Exception as exc:
                    self.ipc.emit("error", source="ipc_parse", message=str(exc))
            loop.call_soon_threadsafe(self.request_shutdown)

        t = threading.Thread(target=_reader, name="smartdive-ipc-stdin", daemon=True)
        t.start()
        await self._shutdown_event.wait()

    async def run(self) -> int:
        model = str(self.config.get("model", "gemini-live-1"))
        self.uia_worker.start()
        self.audio_player.start()
        loop = asyncio.get_running_loop()
        self._loop = loop

        if self.voice_streamer is not None:
            try:
                self.voice_streamer.start(loop, self.audio_queue)
            except Exception as exc:
                LOGGER.warning("Voice input streamer unavailable: %s", exc)
                self.ipc.emit("error", source="voice_input", message=str(exc))

        ipc_task: Optional[asyncio.Task[Any]] = None
        if self.ipc_mode:
            ipc_task = asyncio.create_task(self._stdin_ipc_loop())
            self.ipc.emit(
                "ready",
                assistant_name=self.assistant_name,
                name=self.assistant_name,
                capture_backend=self.capturer.backend,
                model=model,
                voice_enabled=self.voice_streamer is not None,
            )

        self.ipc.emit(
            "status",
            message=f"{self.assistant_name} standing by locally (0 API cost)",
            connected=False,
        )

        try:
            while not self._shutdown_event.is_set():
                # 1. TRUE ZERO-API-COST IDLE STANDBY: keep local mic wake listener & IPC alive
                #    WITHOUT creating a Gemini client or opening a Gemini Live websocket.
                if not self._session_wake_event.is_set():
                    standby_stop = asyncio.Event()
                    standby_audio_task: Optional[asyncio.Task[Any]] = None
                    if self.voice_streamer is not None and self.wake_gate is not None:
                        standby_audio_task = asyncio.create_task(
                            self._standby_audio_loop(standby_stop),
                            name="standby_audio",
                        )
                    wake_wait = asyncio.create_task(
                        self._session_wake_event.wait(), name="standby_wake"
                    )
                    shutdown_wait = asyncio.create_task(
                        self._shutdown_event.wait(), name="standby_shutdown"
                    )
                    try:
                        _, pending = await asyncio.wait(
                            [wake_wait, shutdown_wait],
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in pending:
                            task.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                    finally:
                        standby_stop.set()
                        if standby_audio_task is not None:
                            standby_audio_task.cancel()
                            await asyncio.gather(
                                standby_audio_task, return_exceptions=True
                            )

                if self._shutdown_event.is_set():
                    break

                self._session_wake_event.clear()
                if not self._is_session_wanted():
                    continue

                # 2. Lazily initialize Gemini client & LiveConnectConfig ONLY when activated.
                used_resume_handle: Optional[str] = None
                try:
                    if self._client is None:
                        self._client = create_genai_client(self.config)
                    pinned_memory = self._get_pinned_memory_context()
                    used_resume_handle = self._get_valid_resume_handle()
                    live_config = build_live_connect_config(
                        self.config,
                        assistant_name=self.assistant_name,
                        memory_context=pinned_memory,
                        resume_handle=used_resume_handle,
                    )
                except Exception as exc:
                    LOGGER.warning("Gemini Live initialization unavailable: %s", exc)
                    if self.ipc_mode:
                        self._text_session_active = False
                        self._voice_active = False
                        self._drain_queue(self.text_cmd_queue)
                        if self.wake_gate is not None and self.wake_gate.is_active:
                            self.wake_gate.deactivate(reason="api_unavailable")
                        self.ipc.emit(
                            "status",
                            message=f"Offline standby (Gemini API unavailable: {exc})",
                            connected=False,
                        )
                        continue
                    self.ipc.emit("error", source="init", message=str(exc))
                    return 1

                # 3. Open Gemini Live session for the active turn/conversation.
                self._session_stop_event.clear()
                self._seamless_reconnect = False
                self.vision_engine.reset_baseline()
                self.uia_worker.reset_session_diffs()
                self._drain_queue(self.vision_queue)
                self._last_activity_ts = time.monotonic()

                self.ipc.emit(
                    "status", message=f"Connecting to Gemini Live ({model})..."
                )
                session_error: Optional[str] = None
                session_connected = False
                try:
                    async with self._client.aio.live.connect(
                        model=model, config=live_config
                    ) as session:
                        session_connected = True
                        self._session = session
                        self.ipc.emit(
                            "status",
                            message="Connected to Gemini Live",
                            connected=True,
                            model=model,
                        )
                        # Prime the session with an immediate I-frame when waking via voice
                        # (unless local skill grind / Teach Mode is suppressing live vision).
                        if (
                            self._is_voice_active()
                            and self.text_cmd_queue.empty()
                            and not (
                                self.skill_manager is not None
                                and self.skill_manager.should_suppress_live_vision()
                            )
                        ):
                            try:
                                init_pkt = await self._capture_fresh_iframe(
                                    reason="session_start"
                                )
                                LOGGER.info(
                                    "SEND_INIT_VISION kb=%.1f",
                                    len(init_pkt.jpeg_bytes) / 1024.0,
                                )
                                await session.send_realtime_input(
                                    video=genai_types.Blob(
                                        data=init_pkt.jpeg_bytes,
                                        mime_type="image/jpeg",
                                    )
                                )
                                init_ctx = (
                                    ""
                                    if self._should_suppress_windows_uia()
                                    else self.uia_worker.get_context_summary()
                                )
                                if init_ctx:
                                    await session.send_client_content(
                                        turns=genai_types.Content(
                                            role="user",
                                            parts=[genai_types.Part(text=init_ctx)],
                                        ),
                                        turn_complete=False,
                                    )
                            except Exception as exc:
                                LOGGER.warning("Initial session frame prime failed: %s", exc)
                        tasks: list[asyncio.Task[Any]] = [
                            asyncio.create_task(
                                self._capture_loop(self._session_stop_event),
                                name="capture",
                            ),
                            asyncio.create_task(
                                self._vision_sender_loop(
                                    session, self._session_stop_event
                                ),
                                name="vision_send",
                            ),
                            asyncio.create_task(
                                self._uia_sender_loop(
                                    session, self._session_stop_event
                                ),
                                name="uia_send",
                            ),
                            asyncio.create_task(
                                self._context_sync_loop(
                                    session, self._session_stop_event
                                ),
                                name="context_sync",
                            ),
                            asyncio.create_task(
                                self._text_command_sender_loop(
                                    session, self._session_stop_event
                                ),
                                name="text_send",
                            ),
                            asyncio.create_task(
                                self._escalation_sender_loop(
                                    session, self._session_stop_event
                                ),
                                name="skill_escalation",
                            ),
                            asyncio.create_task(
                                self._receive_loop(
                                    session, self._session_stop_event
                                ),
                                name="receive",
                            ),
                            asyncio.create_task(
                                self._session_idle_watchdog(
                                    self._session_stop_event
                                ),
                                name="idle_watchdog",
                            ),
                        ]
                        if self.voice_streamer is not None:
                            tasks.append(
                                asyncio.create_task(
                                    self.voice_streamer.stream_to_session(
                                        session,
                                        self.audio_queue,
                                        stop_event=self._session_stop_event,
                                    ),
                                    name="voice_send",
                                )
                            )

                        stop_wait = asyncio.create_task(
                            self._session_stop_event.wait(), name="session_stop_wait"
                        )
                        shutdown_wait = asyncio.create_task(
                            self._shutdown_event.wait(), name="shutdown_wait"
                        )
                        done, pending = await asyncio.wait(
                            tasks + [stop_wait, shutdown_wait],
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        self._session_stop_event.set()
                        for task in pending:
                            task.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                        for task in done:
                            if task not in (stop_wait, shutdown_wait):
                                try:
                                    exc = task.exception()
                                except asyncio.CancelledError:
                                    exc = None
                                if exc is not None:
                                    session_error = str(exc)
                                    LOGGER.error(
                                        "Worker task %s failed: %s",
                                        task.get_name(),
                                        exc,
                                    )
                                    self.ipc.emit(
                                        "error",
                                        source=task.get_name(),
                                        message=str(exc),
                                    )
                except Exception as exc:
                    session_error = str(exc)
                    # Unconditionally clear stale resume handle if connect failed before opening
                    if used_resume_handle and not session_connected:
                        LOGGER.warning("Clearing stale resume handle after connect error; retrying fresh.")
                        self._save_resume_handle(None)
                        self._seamless_reconnect = True
                    elif self._resume_handle and any(
                        tok in session_error.lower() for tok in ("handle", "resump", "session not found", "1008")
                    ):
                        self._save_resume_handle(None)
                    LOGGER.error("Gemini Live session error: %s", exc)
                    self.ipc.emit("error", source="live_session", message=str(exc))
                    if not self.ipc_mode and not self._seamless_reconnect:
                        return 1
                finally:
                    self._session = None
                    self.audio_player.flush()
                    self._session_stop_event.clear()
                    # Seamless auto-reconnect on GoAway while keeping Conversation Mode live
                    if (
                        self._seamless_reconnect
                        and not self._shutdown_event.is_set()
                        and self._is_voice_active()
                        and self._get_voice_mode() == "conversation"
                    ):
                        self._seamless_reconnect = False
                        self.ipc.emit(
                            "status",
                            message="Reconnecting Conversation Mode seamlessly...",
                            connected=False,
                        )
                        self._session_wake_event.set()
                    else:
                        self._text_session_active = False
                        if not self._shutdown_event.is_set():
                            if self.wake_gate is not None and self.wake_gate.is_active:
                                self.wake_gate.deactivate(reason="session_closed")
                            self._voice_active = False
                            self.ipc.emit(
                                "status",
                                message=(
                                    f"Gemini Live ended: {session_error}"
                                    if session_error
                                    else "Returned to local standby (0 API cost)"
                                ),
                                connected=False,
                            )

            return 0
        finally:
            if self.skill_manager is not None:
                self.skill_manager.abort_all("shutdown")
            self.request_shutdown()
            if ipc_task is not None and not ipc_task.done():
                ipc_task.cancel()
                await asyncio.gather(ipc_task, return_exceptions=True)
            if self.voice_streamer is not None:
                try:
                    self.voice_streamer.stop()
                except Exception:
                    pass
            self.audio_player.stop()
            self.uia_worker.stop()
            self.capturer.close()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="smartdive_stream.py",
        description="SmartDive DXGI + OpenCV + UIA Delta Vision & Gemini Live Streamer",
    )
    parser.add_argument(
        "--config",
        default="config.json",
        help="Path to SmartDive config.json (default: config.json)",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Override assistant_name from config.json",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run local capture + UIA + delta diff + OpenCV JPEG benchmark without contacting Gemini API",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Benchmark duration in seconds for --dry-run (default: 5.0)",
    )
    parser.add_argument(
        "--ipc",
        action="store_true",
        help="Enable NDJSON stdin/stdout IPC protocol for Electron overlay",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Path to write session log file (default: config.json log_file / smartdive.log)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging to stderr",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config, name_override=args.name)
    if args.name:
        config["assistant_name"] = args.name

    setup_logging(config, verbose=args.verbose, log_file_override=args.log_file)

    if args.dry_run:
        return run_dry_run(config, duration=args.duration)

    if not args.ipc and resolve_gemini_api_key() is None and sys.stdin.isatty():
        print(
            "No Google Gemini API key found (get one at https://aistudio.google.com/apikey).",
            file=sys.stderr,
        )
        try:
            entered = getpass.getpass(
                "Enter your GEMINI_API_KEY (will be encrypted and saved to smartdive.key): "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            entered = ""
        if entered:
            saved = save_encrypted_api_key(entered)
            print(f"Encrypted Gemini API key saved to {saved}", file=sys.stderr)

    runner = SmartDiveStreamRunner(config=config, ipc_mode=args.ipc)

    def _on_signal(_signum: int, _frame: Any) -> None:
        runner.request_shutdown()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except Exception:
            pass

    return asyncio.run(runner.run())


if __name__ == "__main__":
    raise SystemExit(main())
