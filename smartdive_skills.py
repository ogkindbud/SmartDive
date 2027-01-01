#!/usr/bin/env python3
"""SmartDive Watch-and-Learn Skill Engine, Persistent Memory, and Local OpenCV Grind Runner.

Features:
- API-key-hashed local profile store (`skills/<16-hex-hash>/MEMORY.md` + `<skill>/skill.md`).
- Zero-dependency Win32 Watch & Learn recorder (`GetAsyncKeyState` + `GetCursorPos`) with
  pre-click frame ring buffer, 64x64 button template cropping, drag/swipe detection,
  board ROI inference, and voice narration alignment.
- LDPlayer / target-window viewport cropping (`RenderWindow` / `TheRender` client rect) +
  elevation (UIPI) mismatch detection.
- Local OpenCV 7x7 Match-3 HSV board classifier (~100-byte symbolic text grid + greedy solver).
- Tier-1 local autonomous grind runner (0 vision tokens on known screens) with hard safety
  checks: Esc/Stop abort, foreground-window lock, human mouse takeover detection, animation
  settle guard, and strict pause-and-alert on purchase or verification/CAPTCHA screens.
- Optional ADB backend support (via `smartdive_adb.ADBDriver`) so LDPlayer grinds can run
  without hijacking the Windows mouse cursor.
"""

from __future__ import annotations

import asyncio
from collections import deque
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

LOGGER = logging.getLogger("smartdive.skills")

DEFAULT_CANONICAL_WIDTH = 768
MAX_MEMORY_BYTES = 4096

# HSV classification ranges for standard Match-3 gem colors (OpenCV H in [0..179])
# Tuned for vibrant Match-3 palettes such as WWE Champions (Red, Blue, Green, Yellow, Purple, Black, Loot/Gold)
DEFAULT_GEM_COLOR_PROFILES: list[dict[str, Any]] = [
    {"code": "R", "name": "red", "h_ranges": [(0, 10), (168, 179)], "s_min": 95, "v_min": 75, "weight": 1.1},
    {"code": "Y", "name": "yellow", "h_ranges": [(20, 36)], "s_min": 95, "v_min": 110, "weight": 1.0},
    {"code": "G", "name": "green", "h_ranges": [(42, 84)], "s_min": 80, "v_min": 70, "weight": 1.0},
    {"code": "B", "name": "blue", "h_ranges": [(92, 126)], "s_min": 85, "v_min": 75, "weight": 1.0},
    {"code": "P", "name": "purple", "h_ranges": [(127, 165)], "s_min": 65, "v_min": 65, "weight": 1.0},
    {"code": "L", "name": "loot", "h_ranges": [(11, 22)], "s_min": 80, "v_min": 120, "weight": 1.15},
    # Dark / Black gems: low saturation or low value
    {"code": "K", "name": "black", "h_ranges": [(0, 179)], "s_max": 70, "v_max": 95, "weight": 1.0},
]


# ---------------------------------------------------------------------------
# Perceptual dHash & Image Utilities
# ---------------------------------------------------------------------------


def compute_dhash(img_bgr: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) of a BGR image using OpenCV only."""
    if img_bgr is None or img_bgr.size == 0:
        return 0
    if img_bgr.ndim == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | (1 if val else 0)
    return bits


def format_dhash(bits: int) -> str:
    return f"{int(bits) & ((1 << 64) - 1):016x}"


def dhash_distance(a: int, b: int) -> int:
    """Hamming distance between two 64-bit integer hashes."""
    return int((int(a) ^ int(b)).bit_count())


def slugify_skill_name(name: str) -> str:
    raw = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(name or "").strip().lower()).strip("-_")
    return raw[:48] or "unnamed-skill"


def derive_profile_hash(api_key: Optional[str]) -> str:
    """Derive a non-reversible 16-char profile directory ID from the active API key."""
    key = str(api_key or "").strip()
    if not key:
        return "default"
    digest = hashlib.sha256(f"smartdive-skill-profile-v1:{key}".encode("utf-8")).hexdigest()
    return digest[:16]


def resize_canonical(img_bgr: np.ndarray, target_width: int = DEFAULT_CANONICAL_WIDTH) -> np.ndarray:
    """Resize a BGR viewport image to a canonical width while preserving aspect ratio."""
    h, w = img_bgr.shape[:2]
    if w <= 0 or h <= 0:
        return img_bgr
    if w == target_width:
        return img_bgr
    scale = float(target_width) / float(w)
    dst_h = max(2, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(img_bgr, (target_width, dst_h), interpolation=interp)


def crop_template_patch(
    canonical_bgr: np.ndarray,
    rel_x: float,
    rel_y: float,
    patch_size: int = 64,
) -> np.ndarray:
    """Crop a centered square patch (e.g. 64x64) around normalized (rel_x, rel_y)."""
    h, w = canonical_bgr.shape[:2]
    cx = int(round(min(1.0, max(0.0, float(rel_x))) * max(1, w - 1)))
    cy = int(round(min(1.0, max(0.0, float(rel_y))) * max(1, h - 1)))
    size = max(16, min(int(patch_size), w, h))
    half = size // 2
    x0 = max(0, min(w - size, cx - half))
    y0 = max(0, min(h - size, cy - half))
    return canonical_bgr[y0 : y0 + size, x0 : x0 + size].copy()


# ---------------------------------------------------------------------------
# Win32 Target Window / LDPlayer Viewport Finder
# ---------------------------------------------------------------------------


@dataclass
class ViewportRect:
    left: int
    top: int
    width: int
    height: int
    hwnd: int = 0
    child_hwnd: int = 0
    title: str = ""
    process_name: str = ""

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def contains_point(self, px: int, py: int) -> bool:
        return self.left <= px < self.right and self.top <= py < self.bottom

    def pixel_to_rel(self, px: int, py: int) -> tuple[float, float]:
        rx = (float(px - self.left) / float(max(1, self.width)))
        ry = (float(py - self.top) / float(max(1, self.height)))
        return min(1.0, max(0.0, rx)), min(1.0, max(0.0, ry))

    def rel_to_pixel(self, rx: float, ry: float) -> tuple[int, int]:
        px = self.left + int(round(min(1.0, max(0.0, float(rx))) * float(max(1, self.width - 1))))
        py = self.top + int(round(min(1.0, max(0.0, float(ry))) * float(max(1, self.height - 1))))
        return px, py

    def to_dict(self) -> dict[str, Any]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
            "hwnd": self.hwnd,
            "child_hwnd": self.child_hwnd,
            "title": self.title,
            "process_name": self.process_name,
        }


def crop_frame_to_viewport(
    raw_bgr: np.ndarray,
    rect: Optional[ViewportRect],
    *,
    monitor_origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Crop a full-desktop BGR capture to `rect` safely."""
    if rect is None or raw_bgr is None or raw_bgr.size == 0:
        return raw_bgr
    fh, fw = raw_bgr.shape[:2]
    ox, oy = monitor_origin
    x0 = max(0, min(fw - 1, rect.left - ox))
    y0 = max(0, min(fh - 1, rect.top - oy))
    x1 = max(x0 + 1, min(fw, rect.right - ox))
    y1 = max(y0 + 1, min(fh, rect.bottom - oy))
    if (x1 - x0) < 32 or (y1 - y0) < 32:
        return raw_bgr
    return raw_bgr[y0:y1, x0:x1].copy()


class TargetWindowFinder:
    """Win32 window & LDPlayer inner-canvas (`RenderWindow`/`TheRender`) resolver."""

    LDPLAYER_CHILD_CLASSES = ("renderwindow", "therender", "subwin")

    @staticmethod
    def _get_window_text(hwnd: int) -> str:
        if sys.platform != "win32" or not hwnd:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(256)
            ctypes.windll.user32.GetWindowTextW(wintypes.HWND(hwnd), buf, 256)
            return buf.value.strip()
        except Exception:
            return ""

    @staticmethod
    def _get_class_name(hwnd: int) -> str:
        if sys.platform != "win32" or not hwnd:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(128)
            ctypes.windll.user32.GetClassNameW(wintypes.HWND(hwnd), buf, 128)
            return buf.value.strip()
        except Exception:
            return ""

    @staticmethod
    def _get_process_name(hwnd: int) -> str:
        if sys.platform != "win32" or not hwnd:
            return ""
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        try:
            pid = wintypes.DWORD(0)
            ctypes.windll.user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
            if not pid.value:
                return ""
            handle = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value
            )
            if not handle:
                return ""
            try:
                buf = ctypes.create_unicode_buffer(512)
                size = wintypes.DWORD(512)
                if ctypes.windll.kernel32.QueryFullProcessImageNameW(
                    handle, 0, buf, ctypes.byref(size)
                ):
                    return Path(buf.value).name
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            pass
        return ""

    @staticmethod
    def _get_client_screen_rect(hwnd: int) -> Optional[tuple[int, int, int, int]]:
        if sys.platform != "win32" or not hwnd:
            return None
        try:
            user32 = ctypes.windll.user32
            rect = wintypes.RECT()
            if not user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
                return None
            w = int(rect.right - rect.left)
            h = int(rect.bottom - rect.top)
            if w < 32 or h < 32:
                return None
            pt = wintypes.POINT(0, 0)
            if not user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(pt)):
                return None
            return (int(pt.x), int(pt.y), w, h)
        except Exception:
            return None

    @classmethod
    def _find_inner_render_child(
        cls,
        parent_hwnd: int,
        preferred_class: Optional[str] = None,
    ) -> int:
        if sys.platform != "win32" or not parent_hwnd:
            return 0
        user32 = ctypes.windll.user32
        matches: list[tuple[int, int]] = []  # (area, hwnd)
        pref_l = (preferred_class or "").strip().lower()

        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(child_hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(child_hwnd):
                return True
            cname = cls._get_class_name(child_hwnd).lower()
            title = cls._get_window_text(child_hwnd).lower()
            crect = cls._get_client_screen_rect(child_hwnd)
            if crect is None:
                return True
            area = crect[2] * crect[3]
            if pref_l and (cname == pref_l or title == pref_l):
                matches.append((area + 10_000_000, int(child_hwnd)))
            elif cname in cls.LDPLAYER_CHILD_CLASSES or title in cls.LDPLAYER_CHILD_CLASSES:
                matches.append((area, int(child_hwnd)))
            return True

        try:
            user32.EnumChildWindows(wintypes.HWND(parent_hwnd), WNDENUMPROC(_cb), 0)
        except Exception:
            return 0
        if not matches:
            return 0
        matches.sort(key=lambda item: item[0], reverse=True)
        return matches[0][1]

    @classmethod
    def get_viewport_for_hwnd(
        cls,
        hwnd: int,
        *,
        preferred_child_class: Optional[str] = None,
    ) -> Optional[ViewportRect]:
        if sys.platform != "win32" or not hwnd:
            return None
        title = cls._get_window_text(hwnd)
        proc_name = cls._get_process_name(hwnd)
        child_hwnd = cls._find_inner_render_child(hwnd, preferred_class=preferred_child_class)
        target_hwnd = child_hwnd if child_hwnd else hwnd
        crect = cls._get_client_screen_rect(target_hwnd)
        if crect is None and child_hwnd:
            crect = cls._get_client_screen_rect(hwnd)
            child_hwnd = 0
        if crect is None:
            return None
        return ViewportRect(
            left=crect[0],
            top=crect[1],
            width=crect[2],
            height=crect[3],
            hwnd=int(hwnd),
            child_hwnd=int(child_hwnd),
            title=title,
            process_name=proc_name,
        )

    @classmethod
    def find_window(
        cls,
        *,
        title_regex: Optional[str] = None,
        process_names: Optional[list[str]] = None,
        preferred_child_class: Optional[str] = None,
    ) -> Optional[ViewportRect]:
        """Find a matching visible top-level window (e.g. LDPlayer) and its inner viewport."""
        if sys.platform != "win32":
            return None
        user32 = ctypes.windll.user32
        proc_set = {p.strip().lower() for p in (process_names or []) if p and p.strip()}
        title_re = re.compile(title_regex, re.IGNORECASE) if title_regex else None

        # Check active foreground window first
        fg = int(user32.GetForegroundWindow() or 0)
        if fg and user32.IsWindowVisible(fg):
            fg_title = cls._get_window_text(fg)
            fg_proc = cls._get_process_name(fg).lower()
            if (proc_set and fg_proc in proc_set) or (title_re and title_re.search(fg_title)):
                vp = cls.get_viewport_for_hwnd(fg, preferred_child_class=preferred_child_class)
                if vp is not None:
                    return vp

        found: list[int] = []
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            if user32.IsIconic(hwnd):
                return True
            t = cls._get_window_text(hwnd)
            p = cls._get_process_name(hwnd).lower()
            if (proc_set and p in proc_set) or (title_re and t and title_re.search(t)):
                found.append(int(hwnd))
                return False
            return True

        try:
            user32.EnumWindows(WNDENUMPROC(_cb), 0)
        except Exception:
            return None

        if not found:
            return None
        return cls.get_viewport_for_hwnd(found[0], preferred_child_class=preferred_child_class)

    @classmethod
    def get_foreground_viewport(cls) -> Optional[ViewportRect]:
        if sys.platform != "win32":
            return None
        try:
            fg = int(ctypes.windll.user32.GetForegroundWindow() or 0)
            if not fg:
                return None
            return cls.get_viewport_for_hwnd(fg)
        except Exception:
            return None

    @staticmethod
    def is_foreground_hwnd(target_hwnd: int) -> bool:
        if sys.platform != "win32" or not target_hwnd:
            return True
        try:
            fg = int(ctypes.windll.user32.GetForegroundWindow() or 0)
            if fg == target_hwnd:
                return True
            root = int(ctypes.windll.user32.GetAncestor(wintypes.HWND(fg), 2) or 0)  # GA_ROOT=2
            return root == target_hwnd
        except Exception:
            return False

    @staticmethod
    def focus_window(target_hwnd: int) -> bool:
        if sys.platform != "win32" or not target_hwnd:
            return False
        try:
            user32 = ctypes.windll.user32
            if user32.IsIconic(wintypes.HWND(target_hwnd)):
                user32.ShowWindow(wintypes.HWND(target_hwnd), 9)  # SW_RESTORE
            return bool(user32.SetForegroundWindow(wintypes.HWND(target_hwnd)))
        except Exception:
            return False

    @staticmethod
    def is_elevation_mismatch(target_hwnd: int) -> bool:
        """Return True if target window appears elevated (Admin) while SmartDive is not."""
        if sys.platform != "win32" or not target_hwnd:
            return False
        try:
            is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
            if is_admin:
                return False
            pid = wintypes.DWORD(0)
            ctypes.windll.user32.GetWindowThreadProcessId(
                wintypes.HWND(target_hwnd), ctypes.byref(pid)
            )
            if not pid.value:
                return False
            PROCESS_QUERY_INFORMATION = 0x0400
            handle = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_INFORMATION, False, pid.value
            )
            if not handle:
                # Access denied on OpenProcess for a desktop app usually means higher integrity (Admin)
                return True
            ctypes.windll.kernel32.CloseHandle(handle)
            return False
        except Exception:
            return False

    @staticmethod
    def get_cursor_pos() -> Optional[tuple[int, int]]:
        if sys.platform != "win32":
            return None
        try:
            pt = wintypes.POINT()
            if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                return (int(pt.x), int(pt.y))
        except Exception:
            pass
        return None


# ---------------------------------------------------------------------------
# Skill Markdown Codec & Profile-Scoped Store (`skills/<profile_hash>/`)
# ---------------------------------------------------------------------------


class SkillMarkdownCodec:
    """Zero-dependency parser/renderer for SmartDive `skill.md` files."""

    _FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*\r?\n?", re.DOTALL)
    _SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
    _JSON_BLOCK_RE = re.compile(r"```json\s*\r?\n(.*?)\r?\n```", re.DOTALL)

    @classmethod
    def render(cls, spec: dict[str, Any]) -> str:
        meta = dict(spec.get("meta") or {})
        meta.setdefault("schema_version", 1)
        meta.setdefault("updated_at", datetime.now(timezone.utc).isoformat())

        title = str(meta.get("name") or meta.get("skill_id") or "SmartDive Skill")
        goal = str(spec.get("goal") or "Repeat the learned desktop/game workflow safely.").strip()
        guards_block = {
            "guards": list(spec.get("guards") or []),
            "popups": list(spec.get("popups") or []),
        }
        states_block = {"states": list(spec.get("states") or [])}
        match3_block = dict(spec.get("match3") or {"enabled": False})
        notes = list(spec.get("notes") or [])

        parts = [
            "---",
            json.dumps(meta, indent=2, ensure_ascii=False),
            "---",
            "",
            f"# {title}",
            "",
            "## Goal & Strategy",
            goal,
            "",
            "## Global Popups & Guards",
            "```json",
            json.dumps(guards_block, indent=2, ensure_ascii=False),
            "```",
            "",
            "## States & Transitions",
            "```json",
            json.dumps(states_block, indent=2, ensure_ascii=False),
            "```",
            "",
            "## Match-3 Board Rules",
            "```json",
            json.dumps(match3_block, indent=2, ensure_ascii=False),
            "```",
            "",
            "## Learned Notes",
        ]
        if notes:
            for note in notes:
                line = str(note).strip()
                if line:
                    parts.append(line if line.startswith("-") else f"- {line}")
        else:
            parts.append("- (No additional notes yet.)")
        parts.append("")
        return "\n".join(parts)

    @classmethod
    def parse(cls, markdown_text: str) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        body = markdown_text or ""
        fm = cls._FRONTMATTER_RE.match(body)
        if fm:
            raw_fm = fm.group(1).strip()
            try:
                parsed_meta = json.loads(raw_fm)
                if isinstance(parsed_meta, dict):
                    meta = parsed_meta
            except ValueError:
                # Minimal fallback for simple key: value YAML frontmatter
                for ln in raw_fm.splitlines():
                    if ":" in ln:
                        k, v = ln.split(":", 1)
                        meta[k.strip()] = v.strip().strip('"').strip("'")
            body = body[fm.end() :]

        sections: dict[str, str] = {}
        matches = list(cls._SECTION_RE.finditer(body))
        for idx, m in enumerate(matches):
            sec_name = m.group(1).strip().lower()
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
            sections[sec_name] = body[start:end].strip()

        def _extract_json(sec_key: str) -> dict[str, Any]:
            sec = sections.get(sec_key, "")
            jb = cls._JSON_BLOCK_RE.search(sec)
            if not jb:
                return {}
            try:
                val = json.loads(jb.group(1))
                return val if isinstance(val, dict) else {}
            except ValueError:
                return {}

        pg = _extract_json("global popups & guards")
        st = _extract_json("states & transitions")
        m3 = _extract_json("match-3 board rules")
        raw_notes = sections.get("learned notes", "")
        notes = [
            ln.lstrip("- ").strip()
            for ln in raw_notes.splitlines()
            if ln.strip() and not ln.strip().startswith("- (No additional")
        ]

        return {
            "meta": meta,
            "goal": sections.get("goal & strategy", "").strip(),
            "guards": list(pg.get("guards") or []),
            "popups": list(pg.get("popups") or []),
            "states": list(st.get("states") or []),
            "match3": m3 if m3 else {"enabled": False},
            "notes": notes,
            "raw": markdown_text,
        }


class SkillStore:
    """Manages profile-scoped `skills/<profile_hash>/MEMORY.md` and `<skill>/skill.md`."""

    def __init__(
        self,
        base_dir: Path | str = "skills",
        api_key: Optional[str] = None,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.profile_hash = derive_profile_hash(api_key)
        self._lock = threading.RLock()

    def set_api_key(self, api_key: Optional[str]) -> str:
        with self._lock:
            self.profile_hash = derive_profile_hash(api_key)
            return self.profile_hash

    @property
    def profile_dir(self) -> Path:
        return self.base_dir / self.profile_hash

    @property
    def memory_path(self) -> Path:
        return self.profile_dir / "MEMORY.md"

    def skill_dir(self, skill_name: str) -> Path:
        return self.profile_dir / slugify_skill_name(skill_name)

    def skill_md_path(self, skill_name: str) -> Path:
        return self.skill_dir(skill_name) / "skill.md"

    def templates_dir(self, skill_name: str) -> Path:
        return self.skill_dir(skill_name) / "templates"

    def _atomic_write_text(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)

    def read_memory(self) -> str:
        with self._lock:
            if not self.memory_path.is_file():
                return ""
            try:
                return self.memory_path.read_text(encoding="utf-8")[:MAX_MEMORY_BYTES]
            except OSError:
                return ""

    def save_memory(self, entry: str, *, replace: bool = False) -> dict[str, Any]:
        clean = str(entry or "").strip()
        if not clean:
            return {"ok": False, "error": "Memory entry is empty."}
        with self._lock:
            if replace:
                text = f"# SmartDive Memory\n\n{clean}\n"
            else:
                existing = self.read_memory().strip()
                ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
                bullet = f"- [{ts}] {clean}"
                if not existing:
                    text = f"# SmartDive Memory\n\n{bullet}\n"
                else:
                    lines = existing.splitlines()
                    # Deduplicate identical note bodies
                    if not any(clean.lower() in ln.lower() for ln in lines):
                        lines.append(bullet)
                    text = "\n".join(lines) + "\n"
            if len(text.encode("utf-8")) > MAX_MEMORY_BYTES:
                # Trim oldest bullets while preserving header
                lines = text.splitlines()
                header = lines[:2] if lines and lines[0].startswith("#") else ["# SmartDive Memory", ""]
                body = [ln for ln in lines[2:] if ln.strip()]
                while body and len("\n".join(header + body).encode("utf-8")) > MAX_MEMORY_BYTES:
                    body.pop(0)
                text = "\n".join(header + body) + "\n"
            self._atomic_write_text(self.memory_path, text)
            return {
                "ok": True,
                "path": str(self.memory_path),
                "profile_hash": self.profile_hash,
                "bytes": len(text.encode("utf-8")),
            }

    def list_skills(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.profile_dir.is_dir():
                return []
            items: list[dict[str, Any]] = []
            for entry in sorted(self.profile_dir.iterdir()):
                md = entry / "skill.md"
                if not entry.is_dir() or not md.is_file():
                    continue
                try:
                    parsed = SkillMarkdownCodec.parse(md.read_text(encoding="utf-8"))
                    meta = parsed.get("meta") or {}
                    items.append(
                        {
                            "skill_id": meta.get("skill_id") or entry.name,
                            "name": meta.get("name") or entry.name,
                            "app_match": meta.get("app_match") or {},
                            "goal": (parsed.get("goal") or "")[:180],
                            "state_count": len(parsed.get("states") or []),
                            "popup_count": len(parsed.get("popups") or []),
                            "match3_enabled": bool((parsed.get("match3") or {}).get("enabled")),
                            "updated_at": meta.get("updated_at"),
                            "path": str(md),
                        }
                    )
                except Exception as exc:
                    LOGGER.warning("Failed reading skill %s: %s", md, exc)
            return items

    def load_skill(self, skill_name: str) -> Optional[dict[str, Any]]:
        with self._lock:
            md = self.skill_md_path(skill_name)
            if not md.is_file():
                return None
            parsed = SkillMarkdownCodec.parse(md.read_text(encoding="utf-8"))
            parsed["dir"] = str(md.parent)
            parsed["path"] = str(md)
            return parsed

    def save_skill(self, skill_name: str, spec: dict[str, Any]) -> dict[str, Any]:
        slug = slugify_skill_name(skill_name)
        with self._lock:
            sdir = self.skill_dir(slug)
            tdir = sdir / "templates"
            tdir.mkdir(parents=True, exist_ok=True)

            meta = dict(spec.get("meta") or {})
            now_iso = datetime.now(timezone.utc).isoformat()
            meta["schema_version"] = 1
            meta["skill_id"] = slug
            meta.setdefault("name", str(skill_name).strip() or slug)
            meta["profile_hash"] = self.profile_hash
            meta.setdefault("created_at", now_iso)
            meta["updated_at"] = now_iso
            meta.setdefault(
                "loop_policy",
                {
                    "tick_ms": 400,
                    "max_cycles": 50,
                    "max_duration_min": 120,
                    "stall_timeout_sec": 15,
                    "animation_diff_threshold": 0.045,
                },
            )
            meta.setdefault(
                "escalation",
                {
                    "consult_gemini_on_unknown": True,
                    "gemini_cooldown_sec": 15,
                    "max_consecutive_escalations": 3,
                },
            )
            meta.setdefault(
                "safety_stops",
                {
                    "abort_on_window_lost": True,
                    "abort_on_manual_mouse_px": 35,
                    "abort_on_spoken_stop": True,
                    "pause_on_verification_or_purchase": True,
                },
            )

            normalized_spec = {
                "meta": meta,
                "goal": spec.get("goal") or "",
                "guards": list(spec.get("guards") or []),
                "popups": list(spec.get("popups") or []),
                "states": list(spec.get("states") or []),
                "match3": dict(spec.get("match3") or {"enabled": False}),
                "notes": list(spec.get("notes") or []),
            }

            rendered = SkillMarkdownCodec.render(normalized_spec)
            md_path = self.skill_md_path(slug)
            self._atomic_write_text(md_path, rendered)
            return {
                "ok": True,
                "skill_id": slug,
                "path": str(md_path),
                "profile_hash": self.profile_hash,
                "state_count": len(normalized_spec["states"]),
                "popup_count": len(normalized_spec["popups"]),
                "match3_enabled": bool(normalized_spec["match3"].get("enabled")),
            }

    def find_matching_skills(
        self, window_title: str = "", process_name: str = ""
    ) -> list[dict[str, Any]]:
        title_l = (window_title or "").strip().lower()
        proc_l = (process_name or "").strip().lower()
        matched: list[dict[str, Any]] = []
        for item in self.list_skills():
            am = item.get("app_match") or {}
            procs = [str(p).lower() for p in (am.get("process_names") or [])]
            t_re = str(am.get("title_regex") or "").strip()
            hit = False
            if proc_l and procs and proc_l in procs:
                hit = True
            elif title_l and t_re:
                try:
                    if re.search(t_re, title_l, re.IGNORECASE):
                        hit = True
                except re.error:
                    if t_re.lower() in title_l:
                        hit = True
            if hit:
                matched.append(item)
        return matched

    def build_pinned_context(
        self,
        window_title: str = "",
        process_name: str = "",
        rolling_summary: str = "",
    ) -> str:
        """Build compact pinned context for Gemini Live `system_instruction` (never evicted)."""
        blocks: list[str] = []
        mem = self.read_memory().strip()
        if mem:
            blocks.append(f"[PERSISTENT MEMORY (profile={self.profile_hash})]\n{mem[:1800]}")

        all_skills = self.list_skills()
        if all_skills:
            matching = self.find_matching_skills(window_title, process_name)
            names = ", ".join(s["skill_id"] for s in all_skills[:12])
            blocks.append(f"[SAVED SKILLS] Available: {names}")
            for s in matching[:2]:
                loaded = self.load_skill(s["skill_id"])
                if loaded:
                    notes_tail = "; ".join((loaded.get("notes") or [])[-4:])
                    blocks.append(
                        f"[ACTIVE SKILL MATCH: {s['skill_id']}]\n"
                        f"Goal: {loaded.get('goal', '')[:320]}\n"
                        f"States: {len(loaded.get('states') or [])}, "
                        f"Popups: {len(loaded.get('popups') or [])}, "
                        f"Match3: {bool((loaded.get('match3') or {}).get('enabled'))}\n"
                        + (f"Notes: {notes_tail}" if notes_tail else "")
                    )

        if rolling_summary and rolling_summary.strip():
            blocks.append(f"[RECENT CONVERSATION SUMMARY]\n{rolling_summary.strip()[:1200]}")

        return "\n\n".join(blocks).strip()


# ---------------------------------------------------------------------------
# Local OpenCV 7x7 Match-3 Board Classifier & Move Solver (<2ms, 0 tokens)
# ---------------------------------------------------------------------------


@dataclass
class Match3Move:
    r1: int
    c1: int
    r2: int
    c2: int
    color: str
    match_len: int
    score: float
    rel_x1: float
    rel_y1: float
    rel_x2: float
    rel_y2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "from": [self.r1, self.c1],
            "to": [self.r2, self.c2],
            "color": self.color,
            "match_len": self.match_len,
            "score": round(self.score, 2),
            "rel_x1": round(self.rel_x1, 4),
            "rel_y1": round(self.rel_y1, 4),
            "rel_x2": round(self.rel_x2, 4),
            "rel_y2": round(self.rel_y2, 4),
        }


class Match3BoardAnalyzer:
    """Fast local OpenCV HSV Match-3 board parser & greedy swap solver."""

    def __init__(
        self,
        board_roi: tuple[float, float, float, float] = (0.04, 0.44, 0.96, 0.89),
        rows: int = 7,
        cols: int = 7,
        color_weights: Optional[dict[str, float]] = None,
    ) -> None:
        self.board_roi = board_roi
        self.rows = max(3, int(rows))
        self.cols = max(3, int(cols))
        self.color_weights: dict[str, float] = {
            p["code"]: float(p.get("weight", 1.0)) for p in DEFAULT_GEM_COLOR_PROFILES
        }
        if isinstance(color_weights, dict):
            for k, v in color_weights.items():
                self.color_weights[str(k).upper()[:1]] = float(v)

    @staticmethod
    def _classify_hsv(h: float, s: float, v: float) -> str:
        # Very dark or desaturated dark -> Black gem ('K')
        if v < 85 and s < 95:
            return "K"
        if v < 55:
            return "K"
        # Very bright low-saturation white/gray -> unknown/obscured
        if s < 45 and v > 170:
            return "?"
        # Hue-based mapping (OpenCV H is 0..179)
        if (0 <= h <= 9) or (167 <= h <= 179):
            return "R"
        if 10 <= h <= 20:
            return "L" if v >= 135 else "R"
        if 21 <= h <= 38:
            return "Y"
        if 39 <= h <= 86:
            return "G"
        if 87 <= h <= 126:
            return "B"
        if 127 <= h <= 166:
            return "P"
        return "?"

    def parse_board(self, viewport_bgr: np.ndarray) -> tuple[list[list[str]], float]:
        """Classify each cell of `board_roi` into a 1-char gem code and return (grid, confidence)."""
        vh, vw = viewport_bgr.shape[:2]
        x0, y0, x1, y1 = self.board_roi
        px0 = int(round(min(0.95, max(0.0, float(x0))) * vw))
        py0 = int(round(min(0.95, max(0.0, float(y0))) * vh))
        px1 = int(round(min(1.0, max(x0 + 0.05, float(x1))) * vw))
        py1 = int(round(min(1.0, max(y0 + 0.05, float(y1))) * vh))
        board = viewport_bgr[py0:py1, px0:px1]
        if board.size == 0 or board.shape[0] < self.rows * 4 or board.shape[1] < self.cols * 4:
            return ([["?" for _ in range(self.cols)] for _ in range(self.rows)], 0.0)

        hsv = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)
        bh, bw = hsv.shape[:2]
        cell_h = float(bh) / float(self.rows)
        cell_w = float(bw) / float(self.cols)

        grid: list[list[str]] = []
        known = 0
        total = self.rows * self.cols
        for r in range(self.rows):
            row_codes: list[str] = []
            cy0 = int(round((r + 0.27) * cell_h))
            cy1 = max(cy0 + 1, int(round((r + 0.73) * cell_h)))
            for c in range(self.cols):
                cx0 = int(round((c + 0.27) * cell_w))
                cx1 = max(cx0 + 1, int(round((c + 0.73) * cell_w)))
                core = hsv[cy0:cy1, cx0:cx1]
                if core.size == 0:
                    row_codes.append("?")
                    continue
                # Median HSV is robust to sparkles/specular highlights
                med = np.median(core.reshape(-1, 3), axis=0)
                code = self._classify_hsv(float(med[0]), float(med[1]), float(med[2]))
                if code != "?":
                    known += 1
                row_codes.append(code)
            grid.append(row_codes)

        confidence = float(known) / float(max(1, total))
        return grid, confidence

    @staticmethod
    def format_text_board(grid: list[list[str]]) -> str:
        """Render a compact ~100-byte symbolic board string."""
        return "\n".join(" ".join(row) for row in grid)

    @staticmethod
    def _evaluate_matches(grid: list[list[str]]) -> tuple[int, str, int]:
        """Return (total_matched_cells, primary_color, max_line_length) for current grid."""
        rows = len(grid)
        cols = len(grid[0]) if rows else 0
        matched: set[tuple[int, int]] = set()
        max_run = 0
        best_color = "?"

        # Horizontal runs
        for r in range(rows):
            c = 0
            while c < cols:
                ch = grid[r][c]
                if ch == "?":
                    c += 1
                    continue
                end = c + 1
                while end < cols and grid[r][end] == ch:
                    end += 1
                run_len = end - c
                if run_len >= 3:
                    for cc in range(c, end):
                        matched.add((r, cc))
                    if run_len > max_run:
                        max_run = run_len
                        best_color = ch
                c = end

        # Vertical runs
        for c in range(cols):
            r = 0
            while r < rows:
                ch = grid[r][c]
                if ch == "?":
                    r += 1
                    continue
                end = r + 1
                while end < rows and grid[end][c] == ch:
                    end += 1
                run_len = end - r
                if run_len >= 3:
                    for rr in range(r, end):
                        matched.add((rr, c))
                    if run_len > max_run:
                        max_run = run_len
                        best_color = ch
                r = end

        return len(matched), best_color, max_run

    def cell_center_rel(self, r: int, c: int) -> tuple[float, float]:
        x0, y0, x1, y1 = self.board_roi
        rx = x0 + ((c + 0.5) / float(self.cols)) * (x1 - x0)
        ry = y0 + ((r + 0.5) / float(self.rows)) * (y1 - y0)
        return rx, ry

    def find_best_swap(self, grid: list[list[str]]) -> Optional[Match3Move]:
        """Enumerate all legal adjacent swaps and return the highest-scoring Match3Move."""
        rows = len(grid)
        cols = len(grid[0]) if rows else 0
        best: Optional[Match3Move] = None

        candidates: list[tuple[int, int, int, int]] = []
        for r in range(rows):
            for c in range(cols):
                if c + 1 < cols:
                    candidates.append((r, c, r, c + 1))
                if r + 1 < rows:
                    candidates.append((r, c, r + 1, c))

        for r1, c1, r2, c2 in candidates:
            a, b = grid[r1][c1], grid[r2][c2]
            if a == "?" or b == "?" or a == b:
                continue
            grid[r1][c1], grid[r2][c2] = b, a
            total_cells, color, max_run = self._evaluate_matches(grid)
            grid[r1][c1], grid[r2][c2] = a, b

            if max_run < 3 or total_cells < 3:
                continue

            # Score: 5-match >> 4-match >> T/L combo > 3-match, weighted by color & lower-board cascades
            len_bonus = 1.0 if max_run == 3 else (2.6 if max_run == 4 else 4.5)
            combo_bonus = 0.45 * max(0, total_cells - max_run)
            color_w = self.color_weights.get(color, 1.0)
            cascade_bias = 0.08 * (max(r1, r2) / float(max(1, rows - 1)))
            score = (len_bonus + combo_bonus) * color_w + cascade_bias

            if best is None or score > best.score:
                rx1, ry1 = self.cell_center_rel(r1, c1)
                rx2, ry2 = self.cell_center_rel(r2, c2)
                best = Match3Move(
                    r1=r1,
                    c1=c1,
                    r2=r2,
                    c2=c2,
                    color=color,
                    match_len=max_run,
                    score=score,
                    rel_x1=rx1,
                    rel_y1=ry1,
                    rel_x2=rx2,
                    rel_y2=ry2,
                )

        return best


# ---------------------------------------------------------------------------
# Zero-Dependency Watch & Learn Recorder (Win32 ctypes + OpenCV)
# ---------------------------------------------------------------------------


@dataclass
class RecordedAction:
    step_idx: int
    kind: str  # "click" | "drag"
    ts: float
    rel_x: float
    rel_y: float
    rel_x2: Optional[float] = None
    rel_y2: Optional[float] = None
    duration_ms: int = 0
    screen_dhash: str = ""
    template_file: Optional[str] = None
    template_dhash: str = ""
    caused_transition: bool = False
    narration: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "step_idx": self.step_idx,
            "kind": self.kind,
            "rel_x": round(self.rel_x, 4),
            "rel_y": round(self.rel_y, 4),
            "screen_dhash": self.screen_dhash,
            "caused_transition": self.caused_transition,
        }
        if self.kind == "drag":
            d["rel_x2"] = round(self.rel_x2 or self.rel_x, 4)
            d["rel_y2"] = round(self.rel_y2 or self.rel_y, 4)
            d["duration_ms"] = self.duration_ms
        if self.template_file:
            d["template_file"] = self.template_file
            d["template_dhash"] = self.template_dhash
        if self.narration:
            d["narration"] = self.narration
        return d


class Win32InputRecorder:
    """Records user clicks & drags inside a bound viewport with pre-click template crops."""

    VK_LBUTTON = 0x01

    def __init__(
        self,
        skill_name: str,
        goal: str,
        templates_dir: Path,
        capture_fn: Callable[[], Optional[np.ndarray]],
        viewport: ViewportRect,
        emit_event: Optional[Callable[[str, dict[str, Any]], None]] = None,
    ) -> None:
        self.skill_name = slugify_skill_name(skill_name)
        self.goal = goal.strip()
        self.templates_dir = templates_dir
        self.capture_fn = capture_fn
        self.viewport = viewport
        self.emit_event = emit_event

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._frame_ring: deque[tuple[float, np.ndarray]] = deque(maxlen=4)
        self._actions: list[RecordedAction] = []
        self._narration: list[tuple[float, str]] = []
        self._started_ts: float = 0.0

    @property
    def is_recording(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def _emit(self, ev: str, payload: dict[str, Any]) -> None:
        if callable(self.emit_event):
            try:
                self.emit_event(ev, payload)
            except Exception:
                pass

    def add_narration(self, text: str, ts: Optional[float] = None) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        with self._lock:
            self._narration.append((time.monotonic() if ts is None else ts, clean))

    def start(self) -> None:
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        self._stop_event.clear()
        self._started_ts = time.monotonic()
        self._thread = threading.Thread(
            target=self._run_loop, name="smartdive-teach-recorder", daemon=True
        )
        self._thread.start()
        self._emit(
            "skill_state",
            {
                "state": "recording",
                "skill_name": self.skill_name,
                "target_window": self.viewport.title,
                "steps": 0,
            },
        )

    def _capture_canonical_viewport(self) -> Optional[np.ndarray]:
        try:
            raw = self.capture_fn()
            if raw is None or raw.size == 0:
                return None
            # Refresh viewport geometry in case user moved window
            if self.viewport.hwnd:
                fresh = TargetWindowFinder.get_viewport_for_hwnd(self.viewport.hwnd)
                if fresh is not None:
                    self.viewport = fresh
            cropped = crop_frame_to_viewport(raw, self.viewport)
            return resize_canonical(cropped, DEFAULT_CANONICAL_WIDTH)
        except Exception:
            return None

    def _attach_narration(self, ts: float) -> str:
        with self._lock:
            relevant = [
                txt for (nts, txt) in self._narration if -4.5 <= (nts - ts) <= 2.5
            ]
        return " ".join(relevant)[-260:].strip()

    def _record_gesture(
        self,
        frame_down: Optional[np.ndarray],
        down_px: tuple[int, int],
        up_px: tuple[int, int],
        t_down: float,
        t_up: float,
    ) -> None:
        rx0, ry0 = self.viewport.pixel_to_rel(down_px[0], down_px[1])
        rx1, ry1 = self.viewport.pixel_to_rel(up_px[0], up_px[1])
        dist = math.hypot(up_px[0] - down_px[0], up_px[1] - down_px[1])
        kind = "drag" if dist >= 12.0 else "click"
        dur_ms = max(20, int(round((t_up - t_down) * 1000.0)))

        with self._lock:
            # Prune accidental duplicate bounce clicks < 140ms
            if self._actions and (t_down - self._actions[-1].ts) < 0.14 and kind == "click":
                return
            step_idx = len(self._actions) + 1

        screen_hash = ""
        tpl_rel: Optional[str] = None
        tpl_hash = ""
        if frame_down is not None:
            screen_hash = format_dhash(compute_dhash(frame_down))
            if kind == "click":
                patch = crop_template_patch(frame_down, rx0, ry0, patch_size=64)
                tpl_hash = format_dhash(compute_dhash(patch))
                fname = f"step_{step_idx:02d}.png"
                cv2.imwrite(str(self.templates_dir / fname), patch)
                tpl_rel = f"templates/{fname}"

        # Brief settle check (~500ms) to detect screen transitions without blocking polling long
        caused_transition = False
        if frame_down is not None and not self._stop_event.wait(0.45):
            after = self._capture_canonical_viewport()
            if after is not None and after.shape == frame_down.shape:
                diff = cv2.absdiff(
                    cv2.cvtColor(frame_down, cv2.COLOR_BGR2GRAY),
                    cv2.cvtColor(after, cv2.COLOR_BGR2GRAY),
                )
                ratio = float(np.count_nonzero(diff > 18)) / float(diff.size)
                caused_transition = ratio >= 0.18

        action = RecordedAction(
            step_idx=step_idx,
            kind=kind,
            ts=t_down,
            rel_x=rx0,
            rel_y=ry0,
            rel_x2=rx1 if kind == "drag" else None,
            rel_y2=ry1 if kind == "drag" else None,
            duration_ms=dur_ms,
            screen_dhash=screen_hash,
            template_file=tpl_rel,
            template_dhash=tpl_hash,
            caused_transition=caused_transition,
            narration=self._attach_narration(t_down),
        )
        with self._lock:
            self._actions.append(action)
            count = len(self._actions)

        self._emit(
            "skill_state",
            {
                "state": "recording",
                "skill_name": self.skill_name,
                "steps": count,
                "last_action": action.kind,
            },
        )

    def _run_loop(self) -> None:
        if sys.platform != "win32":
            self._stop_event.wait()
            return
        user32 = ctypes.windll.user32
        was_down = False
        down_px = (0, 0)
        t_down = 0.0
        frame_down: Optional[np.ndarray] = None
        last_frame_ts = 0.0

        while not self._stop_event.is_set():
            now = time.monotonic()
            # Keep a rolling pre-click frame ring at ~4 Hz
            if (now - last_frame_ts) >= 0.25:
                snap = self._capture_canonical_viewport()
                if snap is not None:
                    self._frame_ring.append((now, snap))
                last_frame_ts = now

            state = int(user32.GetAsyncKeyState(self.VK_LBUTTON))
            is_down = bool(state & 0x8000)

            if is_down and not was_down:
                pos = TargetWindowFinder.get_cursor_pos()
                if pos is not None and self.viewport.contains_point(pos[0], pos[1]):
                    if (
                        not self.viewport.hwnd
                        or TargetWindowFinder.is_foreground_hwnd(self.viewport.hwnd)
                    ):
                        was_down = True
                        down_px = pos
                        t_down = now
                        frame_down = self._frame_ring[-1][1].copy() if self._frame_ring else self._capture_canonical_viewport()
            elif not is_down and was_down:
                was_down = False
                up_px = TargetWindowFinder.get_cursor_pos() or down_px
                self._record_gesture(frame_down, down_px, up_px, t_down, now)
                frame_down = None

            time.sleep(0.02)

    def stop(self) -> dict[str, Any]:
        """Stop recording and return a compact summary + auto-inferred draft spec."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        with self._lock:
            actions = list(self._actions)
            # Final narration pass for any words spoken right after the last click
            for act in actions:
                if not act.narration:
                    act.narration = self._attach_narration(act.ts)
            narration_text = " ".join(txt for _, txt in self._narration).strip()

        # Auto-infer Match-3 board ROI if 2+ drags clustered inside a rectangular region
        drags = [a for a in actions if a.kind == "drag"]
        inferred_board_roi: Optional[list[float]] = None
        if len(drags) >= 2:
            xs = [v for d in drags for v in (d.rel_x, d.rel_x2 or d.rel_x)]
            ys = [v for d in drags for v in (d.rel_y, d.rel_y2 or d.rel_y)]
            pad_x = max(0.08, (max(xs) - min(xs)) * 0.18)
            pad_y = max(0.08, (max(ys) - min(ys)) * 0.18)
            inferred_board_roi = [
                round(max(0.02, min(xs) - pad_x), 3),
                round(max(0.05, min(ys) - pad_y), 3),
                round(min(0.98, max(xs) + pad_x), 3),
                round(min(0.96, max(ys) + pad_y), 3),
            ]

        # Build draft states from recorded clicks so save_skill works even without complex JSON
        draft_states: list[dict[str, Any]] = []
        for idx, act in enumerate(actions):
            if act.kind == "click" and act.template_file:
                roi = [
                    round(max(0.0, act.rel_x - 0.14), 3),
                    round(max(0.0, act.rel_y - 0.14), 3),
                    round(min(1.0, act.rel_x + 0.14), 3),
                    round(min(1.0, act.rel_y + 0.14), 3),
                ]
                draft_states.append(
                    {
                        "id": f"step_{act.step_idx:02d}",
                        "priority": max(10, 90 - idx * 2),
                        "anchors": [
                            {
                                "template": act.template_file,
                                "roi": roi,
                                "threshold": 0.82,
                            }
                        ],
                        "action": {
                            "type": "click_template_center",
                            "fallback_rel": [round(act.rel_x, 4), round(act.rel_y, 4)],
                            "cooldown_ms": 1400,
                        },
                        "narration": act.narration,
                    }
                )

        self._emit(
            "skill_state",
            {
                "state": "recorded",
                "skill_name": self.skill_name,
                "steps": len(actions),
            },
        )
        return {
            "ok": True,
            "skill_name": self.skill_name,
            "goal": self.goal,
            "target_window": self.viewport.to_dict(),
            "step_count": len(actions),
            "steps": [a.to_dict() for a in actions],
            "narration_summary": narration_text[:600],
            "inferred_board_roi": inferred_board_roi,
            "draft_states": draft_states,
        }


# ---------------------------------------------------------------------------
# Tier-1 Autonomous Local Grind Runner (0 vision tokens on known screens)
# ---------------------------------------------------------------------------


class SkillRunner:
    """Local OpenCV template + Match-3 grind loop with hard safety & escalation guards."""

    def __init__(
        self,
        skill_spec: dict[str, Any],
        skill_dir: Path,
        *,
        capture_fn: Callable[[], Optional[np.ndarray]],
        click_fn: Callable[[float, float, str], dict[str, Any]],
        drag_fn: Callable[[float, float, float, float, int], dict[str, Any]],
        emit_event: Optional[Callable[[str, dict[str, Any]], None]] = None,
        on_escalate: Optional[Callable[[dict[str, Any], np.ndarray], None]] = None,
        use_adb: bool = False,
        adb_driver: Any = None,
        max_cycles: Optional[int] = None,
        max_minutes: Optional[float] = None,
    ) -> None:
        self.spec = skill_spec
        self.skill_dir = Path(skill_dir)
        self.capture_fn = capture_fn
        self.click_fn = click_fn
        self.drag_fn = drag_fn
        self.emit_event = emit_event
        self.on_escalate = on_escalate
        self.use_adb = bool(use_adb and adb_driver is not None)
        self.adb_driver = adb_driver

        meta = skill_spec.get("meta") or {}
        policy = meta.get("loop_policy") or {}
        esc = meta.get("escalation") or {}
        safety = meta.get("safety_stops") or {}

        self.skill_id = str(meta.get("skill_id") or self.skill_dir.name)
        self.tick_s = max(0.15, float(policy.get("tick_ms", 400)) / 1000.0)
        self.max_cycles = int(max_cycles if max_cycles is not None else policy.get("max_cycles", 50))
        self.max_duration_s = float(
            (max_minutes if max_minutes is not None else policy.get("max_duration_min", 120)) * 60.0
        )
        self.stall_timeout_s = max(5.0, float(policy.get("stall_timeout_sec", 15.0)))
        self.anim_diff_thresh = float(policy.get("animation_diff_threshold", 0.045))

        self.consult_gemini = bool(esc.get("consult_gemini_on_unknown", True))
        self.gemini_cooldown_s = max(5.0, float(esc.get("gemini_cooldown_sec", 15.0)))
        self.max_escalations = max(1, int(esc.get("max_consecutive_escalations", 3)))

        self.abort_on_window_lost = bool(safety.get("abort_on_window_lost", True))
        self.takeover_px = int(safety.get("abort_on_manual_mouse_px", 35))

        self._templates: dict[str, np.ndarray] = {}
        self._load_templates()

        m3 = skill_spec.get("match3") or {}
        self.match3_enabled = bool(m3.get("enabled", False))
        roi_raw = m3.get("board_roi") or [0.04, 0.44, 0.96, 0.89]
        grid_cfg = m3.get("grid") or {}
        self.match3_analyzer = Match3BoardAnalyzer(
            board_roi=(float(roi_raw[0]), float(roi_raw[1]), float(roi_raw[2]), float(roi_raw[3])),
            rows=int(grid_cfg.get("rows", 7)),
            cols=int(grid_cfg.get("cols", 7)),
            color_weights=m3.get("color_weights"),
        )
        self.swipe_duration_ms = int(m3.get("swipe_duration_ms", 200))
        self.finisher_buttons: list[dict[str, Any]] = list(m3.get("finisher_buttons") or [])

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._viewport: Optional[ViewportRect] = None
        self._last_cmd_cursor: Optional[tuple[int, int]] = None
        self._cooldown_until: dict[str, float] = {}
        self._prev_gray: Optional[np.ndarray] = None

        self.state: str = "idle"
        self.cycles: int = 0
        self.actions_taken: int = 0
        self.last_action_desc: str = ""
        self.pause_reason: str = ""
        self._started_ts: float = 0.0
        self._last_progress_ts: float = 0.0
        self._last_escalation_ts: float = 0.0
        self._consecutive_escalations: int = 0

    def _emit(self, ev: str, payload: dict[str, Any]) -> None:
        if callable(self.emit_event):
            try:
                self.emit_event(ev, payload)
            except Exception:
                pass

    def _load_templates(self) -> None:
        self._templates.clear()
        refs: set[str] = set()
        for g in self.spec.get("guards") or []:
            if g.get("template"):
                refs.add(str(g["template"]))
        for p in self.spec.get("popups") or []:
            if p.get("template"):
                refs.add(str(p["template"]))
        for s in self.spec.get("states") or []:
            for a in s.get("anchors") or []:
                if a.get("template"):
                    refs.add(str(a["template"]))
        for f in (self.spec.get("match3") or {}).get("finisher_buttons") or []:
            if f.get("ready_template"):
                refs.add(str(f["ready_template"]))

        for rel in refs:
            full = (self.skill_dir / rel).resolve()
            try:
                full.relative_to(self.skill_dir.resolve())
            except ValueError:
                continue
            if full.is_file():
                img = cv2.imread(str(full), cv2.IMREAD_COLOR)
                if img is not None and img.size > 0:
                    self._templates[rel] = img

    def reload_spec(self, new_spec: dict[str, Any]) -> None:
        self.spec = new_spec
        self._load_templates()
        m3 = new_spec.get("match3") or {}
        self.match3_enabled = bool(m3.get("enabled", False))
        self.finisher_buttons = list(m3.get("finisher_buttons") or [])

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def status_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "state": self.state,
            "backend": "adb" if self.use_adb else "windows",
            "cycles": self.cycles,
            "max_cycles": self.max_cycles,
            "actions_taken": self.actions_taken,
            "last_action": self.last_action_desc,
            "pause_reason": self.pause_reason,
            "elapsed_sec": round(time.monotonic() - self._started_ts, 1) if self._started_ts else 0.0,
        }

    def start(self) -> dict[str, Any]:
        if not self.use_adb:
            am = (self.spec.get("meta") or {}).get("app_match") or {}
            vp = TargetWindowFinder.find_window(
                title_regex=am.get("title_regex"),
                process_names=am.get("process_names"),
                preferred_child_class=am.get("child_window_class"),
            )
            if vp is None:
                vp = TargetWindowFinder.get_foreground_viewport()
            if vp is None:
                return {"ok": False, "error": "Target window not found. Open the app/LDPlayer first."}
            self._viewport = vp
            if TargetWindowFinder.is_elevation_mismatch(vp.hwnd):
                LOGGER.warning(
                    "Target window %r appears elevated (Admin). Windows mouse input may be blocked by UIPI; consider enabling ADB mode.",
                    vp.title,
                )

        self._stop_event.clear()
        self._pause_event.clear()
        self._started_ts = time.monotonic()
        self._last_progress_ts = self._started_ts
        self._consecutive_escalations = 0
        self.state = "running"
        self.pause_reason = ""
        self._thread = threading.Thread(
            target=self._run_loop, name=f"smartdive-skill-{self.skill_id}", daemon=True
        )
        self._thread.start()
        self._emit("skill_state", self.status_dict())
        return {"ok": True, **self.status_dict()}

    def pause(self, reason: str = "paused") -> None:
        self._pause_event.set()
        self.state = "paused"
        self.pause_reason = reason
        self._emit("skill_state", self.status_dict())

    def resume(self) -> None:
        self._last_cmd_cursor = None
        self._last_progress_ts = time.monotonic()
        self._consecutive_escalations = 0
        self.pause_reason = ""
        self.state = "running"
        self._pause_event.clear()
        self._emit("skill_state", self.status_dict())

    def stop(self, reason: str = "stopped") -> None:
        self._stop_event.set()
        self._pause_event.clear()
        self.state = "stopped"
        self.pause_reason = reason
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() != self._thread:
            self._thread.join(timeout=2.0)
        self._emit("skill_state", self.status_dict())

    def _match_template(
        self,
        frame_bgr: np.ndarray,
        tpl_key: str,
        roi: Optional[list[float]],
        threshold: float,
    ) -> Optional[tuple[float, float, float]]:
        """Match `tpl_key` inside fractional `roi` of `frame_bgr`.

        Returns `(rel_cx, rel_cy, score)` if matched >= threshold, else None.
        """
        tpl = self._templates.get(tpl_key)
        if tpl is None:
            return None
        fh, fw = frame_bgr.shape[:2]
        th, tw = tpl.shape[:2]
        if roi and len(roi) == 4:
            x0 = max(0, int(round(float(roi[0]) * fw)))
            y0 = max(0, int(round(float(roi[1]) * fh)))
            x1 = min(fw, int(round(float(roi[2]) * fw)))
            y1 = min(fh, int(round(float(roi[3]) * fh)))
        else:
            x0, y0, x1, y1 = 0, 0, fw, fh

        if (x1 - x0) < tw or (y1 - y0) < th:
            return None
        sub = frame_bgr[y0:y1, x0:x1]
        res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) < float(threshold):
            return None
        cx = x0 + max_loc[0] + tw * 0.5
        cy = y0 + max_loc[1] + th * 0.5
        return (cx / float(fw), cy / float(fh), float(max_val))

    def _perform_click(self, rel_x: float, rel_y: float) -> None:
        if self.use_adb and self.adb_driver is not None:
            self.adb_driver.tap(rel_x * 1000.0, rel_y * 1000.0, normalized=True)
            return
        if self._viewport is None:
            return
        px, py = self._viewport.rel_to_pixel(rel_x, rel_y)
        self.click_fn(float(px), float(py), "left")
        self._last_cmd_cursor = TargetWindowFinder.get_cursor_pos()

    def _perform_drag(self, rx1: float, ry1: float, rx2: float, ry2: float, dur_ms: int) -> None:
        if self.use_adb and self.adb_driver is not None:
            self.adb_driver.swipe(
                rx1 * 1000.0, ry1 * 1000.0, rx2 * 1000.0, ry2 * 1000.0, dur_ms, normalized=True
            )
            return
        if self._viewport is None:
            return
        px1, py1 = self._viewport.rel_to_pixel(rx1, ry1)
        px2, py2 = self._viewport.rel_to_pixel(rx2, ry2)
        self.drag_fn(float(px1), float(py1), float(px2), float(py2), dur_ms)
        self._last_cmd_cursor = TargetWindowFinder.get_cursor_pos()

    def _capture_viewport_frame(self) -> Optional[np.ndarray]:
        if self.use_adb and self.adb_driver is not None:
            frame = self.adb_driver.capture_frame()
            return resize_canonical(frame, DEFAULT_CANONICAL_WIDTH) if frame is not None else None
        raw = self.capture_fn()
        if raw is None or raw.size == 0:
            return None
        if self._viewport and self._viewport.hwnd:
            fresh = TargetWindowFinder.get_viewport_for_hwnd(self._viewport.hwnd)
            if fresh is not None:
                self._viewport = fresh
        cropped = crop_frame_to_viewport(raw, self._viewport)
        return resize_canonical(cropped, DEFAULT_CANONICAL_WIDTH)

    def _check_safety_before_action(self) -> bool:
        if self._stop_event.is_set() or self._pause_event.is_set():
            return False
        if not self.use_adb and self._viewport is not None:
            if self.abort_on_window_lost and self._viewport.hwnd:
                if not TargetWindowFinder.is_foreground_hwnd(self._viewport.hwnd):
                    self.pause("Target window lost focus (user switched windows)")
                    return False
            if self._last_cmd_cursor is not None and self.takeover_px > 0:
                cur = TargetWindowFinder.get_cursor_pos()
                if cur is not None:
                    moved = math.hypot(
                        cur[0] - self._last_cmd_cursor[0],
                        cur[1] - self._last_cmd_cursor[1],
                    )
                    if moved > self.takeover_px:
                        self.pause("Human mouse takeover detected")
                        return False
        return True

    def _step_once(self, frame_bgr: np.ndarray) -> bool:
        """Evaluate one settled frame. Return True if a local action was executed."""
        now = time.monotonic()

        # 1. Safety guards FIRST (purchase prompts, verification/CAPTCHA screens, etc.)
        for guard in self.spec.get("guards") or []:
            hit = self._match_template(
                frame_bgr,
                str(guard.get("template") or ""),
                guard.get("roi"),
                float(guard.get("threshold", 0.82)),
            )
            if hit is not None:
                reason = str(
                    guard.get("reason")
                    or f"Safety guard triggered ({guard.get('id', 'guard')}) — human review required"
                )
                self.pause(reason)
                self._emit(
                    "skill_escalation",
                    {"skill_id": self.skill_id, "kind": "guard", "reason": reason},
                )
                return False

        # 2. Global popups (OK / Continue / Claim)
        popups = sorted(
            self.spec.get("popups") or [],
            key=lambda p: float(p.get("priority", 50)),
            reverse=True,
        )
        for pop in popups:
            pid = str(pop.get("id") or "popup")
            if now < self._cooldown_until.get(pid, 0.0):
                continue
            hit = self._match_template(
                frame_bgr,
                str(pop.get("template") or ""),
                pop.get("roi"),
                float(pop.get("threshold", 0.83)),
            )
            if hit is not None:
                if not self._check_safety_before_action():
                    return False
                self._perform_click(hit[0], hit[1])
                act = pop.get("action") or {}
                cd = float(act.get("cooldown_ms", 1200)) / 1000.0
                self._cooldown_until[pid] = now + cd
                self.actions_taken += 1
                self.last_action_desc = f"popup:{pid}"
                return True

        # 3. Learned States (Fight, Rematch, In-Battle Match-3)
        states = sorted(
            self.spec.get("states") or [],
            key=lambda s: float(s.get("priority", 50)),
            reverse=True,
        )
        for st in states:
            sid = str(st.get("id") or "state")
            if now < self._cooldown_until.get(sid, 0.0):
                continue
            anchors = st.get("anchors") or []
            matched_pos: Optional[tuple[float, float, float]] = None
            all_ok = bool(anchors)
            for anc in anchors:
                hit = self._match_template(
                    frame_bgr,
                    str(anc.get("template") or ""),
                    anc.get("roi"),
                    float(anc.get("threshold", 0.82)),
                )
                if hit is None:
                    all_ok = False
                    break
                if matched_pos is None:
                    matched_pos = hit
            if not all_ok:
                continue

            act = st.get("action") or {}
            act_type = str(act.get("type") or "click_template_center")
            cd = float(act.get("cooldown_ms", 1400)) / 1000.0

            if act_type == "match3_turn":
                if self._run_match3_turn(frame_bgr):
                    self._cooldown_until[sid] = now + cd
                    return True
                continue

            if not self._check_safety_before_action():
                return False
            if matched_pos is not None:
                self._perform_click(matched_pos[0], matched_pos[1])
            elif isinstance(act.get("fallback_rel"), list) and len(act["fallback_rel"]) == 2:
                self._perform_click(float(act["fallback_rel"][0]), float(act["fallback_rel"][1]))
            else:
                continue

            self._cooldown_until[sid] = now + cd
            self.actions_taken += 1
            if st.get("counts_as_cycle"):
                self.cycles += 1
            self.last_action_desc = f"state:{sid}"
            return True

        # 4. Fallback direct Match-3 turn if enabled and board is clearly visible
        if self.match3_enabled:
            if now >= self._cooldown_until.get("__match3__", 0.0):
                if self._run_match3_turn(frame_bgr):
                    self._cooldown_until["__match3__"] = now + 1.3
                    return True

        return False

    def _run_match3_turn(self, frame_bgr: np.ndarray) -> bool:
        # Check charged finisher/signature buttons first
        for fin in self.finisher_buttons:
            tpl = str(fin.get("ready_template") or "")
            if tpl:
                hit = self._match_template(
                    frame_bgr, tpl, fin.get("roi"), float(fin.get("threshold", 0.80))
                )
                if hit is not None:
                    if not self._check_safety_before_action():
                        return False
                    self._perform_click(hit[0], hit[1])
                    self.actions_taken += 1
                    self.last_action_desc = f"finisher:{fin.get('id', 'move')}"
                    return True

        grid, conf = self.match3_analyzer.parse_board(frame_bgr)
        if conf < 0.65:
            return False
        move = self.match3_analyzer.find_best_swap(grid)
        if move is None:
            return False
        if not self._check_safety_before_action():
            return False
        self._perform_drag(
            move.rel_x1, move.rel_y1, move.rel_x2, move.rel_y2, self.swipe_duration_ms
        )
        self.actions_taken += 1
        self.last_action_desc = f"match3:{move.color}x{move.match_len} ({move.r1},{move.c1})->({move.r2},{move.c2})"
        return True

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                time.sleep(0.15)
                continue

            now = time.monotonic()
            if self.cycles >= self.max_cycles:
                self.stop(f"Reached max cycles ({self.max_cycles})")
                break
            if (now - self._started_ts) >= self.max_duration_s:
                self.stop("Reached max duration")
                break

            if not self._check_safety_before_action():
                continue

            frame = self._capture_viewport_frame()
            if frame is None:
                time.sleep(self.tick_s)
                continue

            # Animation / cascade settle check
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
                diff_ratio = float(np.count_nonzero(cv2.absdiff(gray, self._prev_gray) > 16)) / float(gray.size)
                self._prev_gray = gray
                if diff_ratio > self.anim_diff_thresh:
                    # Board or screen is mid-animation; wait for it to settle
                    time.sleep(self.tick_s)
                    continue
            else:
                self._prev_gray = gray

            acted = self._step_once(frame)
            if acted:
                self._last_progress_ts = time.monotonic()
                self._consecutive_escalations = 0
                self._emit("skill_progress", self.status_dict())
            elif (time.monotonic() - self._last_progress_ts) >= self.stall_timeout_s:
                # Unknown screen / stall -> pause and escalate (never brute-force unknown prompts)
                if (
                    self.consult_gemini
                    and callable(self.on_escalate)
                    and (time.monotonic() - self._last_escalation_ts) >= self.gemini_cooldown_s
                    and self._consecutive_escalations < self.max_escalations
                ):
                    self._last_escalation_ts = time.monotonic()
                    self._consecutive_escalations += 1
                    self.pause("Unknown screen — consulting Gemini Coach")
                    try:
                        self.on_escalate(self.status_dict(), frame)
                    except Exception as exc:
                        LOGGER.warning("Gemini Coach escalation failed: %s", exc)
                else:
                    self.pause("Stalled on unrecognized screen — awaiting user")
                    self._emit(
                        "skill_escalation",
                        {
                            "skill_id": self.skill_id,
                            "kind": "stall",
                            "reason": "Unrecognized screen or verification prompt — please review manually.",
                        },
                    )

            time.sleep(self.tick_s)


# ---------------------------------------------------------------------------
# SkillManager: High-Level Coordinator Wired into SmartDiveStreamRunner
# ---------------------------------------------------------------------------


class SkillManager:
    """Coordinates SkillStore, Teach Mode recorder, Local SkillRunner, and optional ADB."""

    def __init__(
        self,
        *,
        skills_dir: Path | str = "skills",
        api_key: Optional[str] = None,
        capture_fn: Callable[[], Optional[np.ndarray]],
        click_fn: Callable[[float, float, str], dict[str, Any]],
        drag_fn: Callable[[float, float, float, float, int], dict[str, Any]],
        emit_event: Optional[Callable[[str, dict[str, Any]], None]] = None,
        on_escalate: Optional[Callable[[dict[str, Any], np.ndarray], None]] = None,
        adb_driver: Any = None,
        input_backend: str = "windows",
    ) -> None:
        self.store = SkillStore(base_dir=skills_dir, api_key=api_key)
        self.capture_fn = capture_fn
        self.click_fn = click_fn
        self.drag_fn = drag_fn
        self.emit_event = emit_event
        self.on_escalate = on_escalate
        self.adb_driver = adb_driver
        self.input_backend = "adb" if str(input_backend).strip().lower() == "adb" else "windows"

        self._recorder: Optional[Win32InputRecorder] = None
        self._last_recording: Optional[dict[str, Any]] = None
        self._runner: Optional[SkillRunner] = None
        self._lock = threading.RLock()

    def set_api_key(self, api_key: Optional[str]) -> str:
        return self.store.set_api_key(api_key)

    @property
    def is_recording(self) -> bool:
        return self._recorder is not None and self._recorder.is_recording

    @property
    def is_grinding(self) -> bool:
        return self._runner is not None and self._runner.is_running and self._runner.state == "running"

    def should_suppress_live_vision(self) -> bool:
        """Return True during Teach Mode or active Tier-1 local grind (0 vision token burn)."""
        return self.is_recording or self.is_grinding

    def on_user_transcript(self, text: str) -> None:
        if self._recorder is not None and self._recorder.is_recording:
            self._recorder.add_narration(text)

    def abort_all(self, reason: str = "stop") -> None:
        with self._lock:
            if self._runner is not None and self._runner.is_running:
                self._runner.stop(reason=reason)
            if self._recorder is not None and self._recorder.is_recording:
                self._recorder.stop()
                self._recorder = None

    def set_input_backend(self, backend: str) -> dict[str, Any]:
        norm = str(backend or "").strip().lower()
        if norm not in ("windows", "adb"):
            return {"ok": False, "error": f"Invalid backend '{backend}'. Use 'windows' or 'adb'."}
        if norm == "adb":
            if self.adb_driver is None or not self.adb_driver.is_available():
                return {
                    "ok": False,
                    "error": "ADB backend requested, but no online LDPlayer/ADB device was detected.",
                    "adb_status": self.adb_driver.status_dict() if self.adb_driver else None,
                }
        self.input_backend = norm
        if callable(self.emit_event):
            self.emit_event("status", {"message": f"Input backend switched to {norm.upper()}"})
        return {"ok": True, "input_backend": self.input_backend}

    def start_learning(
        self,
        skill_name: str,
        goal: str = "",
        target_app: str = "LDPlayer",
    ) -> dict[str, Any]:
        with self._lock:
            if self._runner is not None and self._runner.is_running:
                self._runner.stop("starting_learning")
            if self._recorder is not None and self._recorder.is_recording:
                self._recorder.stop()

            slug = slugify_skill_name(skill_name)
            t_app = (target_app or "").strip()
            vp = TargetWindowFinder.find_window(
                title_regex=re.escape(t_app) if t_app else None,
                process_names=["dnplayer.exe"] if "ldplayer" in t_app.lower() else None,
                preferred_child_class="RenderWindow" if "ldplayer" in t_app.lower() else None,
            )
            if vp is None:
                vp = TargetWindowFinder.get_foreground_viewport()
            if vp is None:
                return {"ok": False, "error": "Could not locate a visible target window to record."}

            rec = Win32InputRecorder(
                skill_name=slug,
                goal=goal,
                templates_dir=self.store.templates_dir(slug),
                capture_fn=self.capture_fn,
                viewport=vp,
                emit_event=self.emit_event,
            )
            rec.start()
            self._recorder = rec
            return {
                "ok": True,
                "state": "recording",
                "skill_name": slug,
                "target_window": vp.to_dict(),
                "message": "Watching your clicks, drags, and narration. Demonstrate the loop, then tell me to save it.",
            }

    def stop_learning(self, discard: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._recorder is None:
                return {"ok": False, "error": "Not currently recording a skill."}
            summary = self._recorder.stop()
            self._recorder = None
            if discard:
                self._last_recording = None
                return {"ok": True, "discarded": True}
            self._last_recording = summary
            return summary

    def save_skill(
        self,
        skill_name: str,
        goal_summary: str,
        *,
        app_match_title: str = "LDPlayer",
        states_json: str = "",
        popups_json: str = "",
        match3_json: str = "",
        notes: str = "",
    ) -> dict[str, Any]:
        slug = slugify_skill_name(skill_name)
        existing = self.store.load_skill(slug) or {}
        rec = self._last_recording if (self._last_recording and self._last_recording.get("skill_name") == slug) else None

        def _parse_json_list(raw: str, fallback: list[Any]) -> list[Any]:
            if not raw or not raw.strip():
                return fallback
            try:
                val = json.loads(raw)
                return val if isinstance(val, list) else fallback
            except ValueError:
                return fallback

        def _parse_json_dict(raw: str, fallback: dict[str, Any]) -> dict[str, Any]:
            if not raw or not raw.strip():
                return fallback
            try:
                val = json.loads(raw)
                return val if isinstance(val, dict) else fallback
            except ValueError:
                return fallback

        default_states = (rec.get("draft_states") if rec else None) or existing.get("states") or []
        states = _parse_json_list(states_json, default_states)
        popups = _parse_json_list(popups_json, existing.get("popups") or [])

        default_match3 = dict(existing.get("match3") or {"enabled": False})
        if rec and rec.get("inferred_board_roi") and not default_match3.get("enabled"):
            default_match3 = {
                "enabled": True,
                "board_roi": rec["inferred_board_roi"],
                "grid": {"rows": 7, "cols": 7},
                "swipe_duration_ms": 200,
                "finisher_buttons": [],
            }
        match3 = _parse_json_dict(match3_json, default_match3)

        # Infer app_match from recording or argument
        t_win = (rec.get("target_window") if rec else None) or {}
        proc_names = [t_win["process_name"]] if t_win.get("process_name") else (
            ["dnplayer.exe"] if "ldplayer" in (app_match_title or "").lower() else []
        )
        meta = dict(existing.get("meta") or {})
        meta["name"] = str(skill_name).strip() or slug
        meta["app_match"] = {
            "process_names": proc_names,
            "title_regex": str(app_match_title or t_win.get("title") or "LDPlayer"),
            "child_window_class": "RenderWindow" if "ldplayer" in (app_match_title or "").lower() else "",
            "canonical_size": [DEFAULT_CANONICAL_WIDTH, 432],
        }

        note_list = list(existing.get("notes") or [])
        if notes and notes.strip():
            note_list.append(notes.strip())

        res = self.store.save_skill(
            slug,
            {
                "meta": meta,
                "goal": goal_summary or (rec.get("goal") if rec else "") or existing.get("goal") or "",
                "guards": existing.get("guards") or [],
                "popups": popups,
                "states": states,
                "match3": match3,
                "notes": note_list,
            },
        )
        if res.get("ok") and callable(self.emit_event):
            self.emit_event("skill_saved", res)
        return res

    def run_skill(
        self,
        skill_name: str,
        *,
        max_cycles: int = 50,
        max_minutes: float = 120.0,
        backend: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            spec = self.store.load_skill(skill_name)
            if spec is None:
                return {
                    "ok": False,
                    "error": f"Skill '{skill_name}' not found.",
                    "available": [s["skill_id"] for s in self.store.list_skills()],
                }
            if self._runner is not None and self._runner.is_running:
                self._runner.stop("starting_new_skill")

            chosen_backend = (backend or self.input_backend).strip().lower()
            use_adb = chosen_backend == "adb" and self.adb_driver is not None and self.adb_driver.is_available()
            if chosen_backend == "adb" and not use_adb:
                LOGGER.warning("ADB requested for run_skill but offline; falling back to Windows backend.")

            runner = SkillRunner(
                spec,
                self.store.skill_dir(skill_name),
                capture_fn=self.capture_fn,
                click_fn=self.click_fn,
                drag_fn=self.drag_fn,
                emit_event=self.emit_event,
                on_escalate=self.on_escalate,
                use_adb=use_adb,
                adb_driver=self.adb_driver,
                max_cycles=max_cycles,
                max_minutes=max_minutes,
            )
            res = runner.start()
            if res.get("ok"):
                self._runner = runner
            return res

    def control_skill(self, action: str, reason: str = "") -> dict[str, Any]:
        act = str(action or "").strip().lower()
        with self._lock:
            if self._runner is None:
                return {"ok": False, "error": "No active skill runner."}
            if act == "pause":
                self._runner.pause(reason or "Paused by user/assistant")
            elif act == "resume":
                self._runner.resume()
            elif act == "stop":
                self._runner.stop(reason or "Stopped by user/assistant")
            elif act == "status":
                pass
            else:
                return {"ok": False, "error": f"Unknown control_skill action: {action}"}
            return {"ok": True, **self._runner.status_dict()}

    def patch_skill(
        self,
        skill_name: str,
        kind: str,
        entry_id: str,
        *,
        x: Optional[float] = None,
        y: Optional[float] = None,
        note: str = "",
        reason: str = "",
    ) -> dict[str, Any]:
        """Learn a new popup, state, guard, or note into an existing `skill.md` and hot-reload."""
        spec = self.store.load_skill(skill_name)
        if spec is None:
            return {"ok": False, "error": f"Skill '{skill_name}' not found."}

        k = str(kind or "").strip().lower()
        if k == "note":
            if note.strip():
                spec.setdefault("notes", []).append(note.strip())
        elif k in ("popup", "state", "guard"):
            if x is None or y is None:
                return {"ok": False, "error": f"patch_skill({k}) requires x and y coordinates (0..1000)."}
            rel_x = min(1.0, max(0.0, float(x) / 1000.0))
            rel_y = min(1.0, max(0.0, float(y) / 1000.0))

            # Grab fresh viewport frame & crop 64x64 template around (rel_x, rel_y)
            raw = (
                self.adb_driver.capture_frame()
                if (self.input_backend == "adb" and self.adb_driver and self.adb_driver.is_available())
                else self.capture_fn()
            )
            if raw is None or raw.size == 0:
                return {"ok": False, "error": "Unable to capture screen for template patch."}
            if self.input_backend != "adb":
                am = (spec.get("meta") or {}).get("app_match") or {}
                vp = TargetWindowFinder.find_window(
                    title_regex=am.get("title_regex"),
                    process_names=am.get("process_names"),
                    preferred_child_class=am.get("child_window_class"),
                )
                if vp is not None:
                    raw = crop_frame_to_viewport(raw, vp)
            canon = resize_canonical(raw, DEFAULT_CANONICAL_WIDTH)
            patch = crop_template_patch(canon, rel_x, rel_y, patch_size=64)
            tpl_name = f"{k}_{slugify_skill_name(entry_id)}.png"
            tdir = self.store.templates_dir(skill_name)
            tdir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(tdir / tpl_name), patch)
            tpl_rel = f"templates/{tpl_name}"
            roi = [
                round(max(0.0, rel_x - 0.14), 3),
                round(max(0.0, rel_y - 0.14), 3),
                round(min(1.0, rel_x + 0.14), 3),
                round(min(1.0, rel_y + 0.14), 3),
            ]
            if k == "popup":
                spec.setdefault("popups", []).append(
                    {
                        "id": entry_id,
                        "priority": 90,
                        "template": tpl_rel,
                        "dhash": format_dhash(compute_dhash(patch)),
                        "roi": roi,
                        "threshold": 0.83,
                        "action": {"type": "click_template_center", "cooldown_ms": 1200},
                    }
                )
            elif k == "guard":
                spec.setdefault("guards", []).append(
                    {
                        "id": entry_id,
                        "template": tpl_rel,
                        "roi": roi,
                        "threshold": 0.82,
                        "action": "pause_and_ask_user",
                        "reason": reason or note or f"Guard '{entry_id}' matched — manual review required.",
                    }
                )
            else:
                spec.setdefault("states", []).append(
                    {
                        "id": entry_id,
                        "priority": 75,
                        "anchors": [{"template": tpl_rel, "roi": roi, "threshold": 0.82}],
                        "action": {
                            "type": "click_template_center",
                            "fallback_rel": [round(rel_x, 4), round(rel_y, 4)],
                            "cooldown_ms": 1400,
                        },
                    }
                )
        else:
            return {"ok": False, "error": f"Unknown patch kind: {kind}"}

        saved = self.store.save_skill(skill_name, spec)
        if saved.get("ok") and self._runner is not None and self._runner.skill_id == slugify_skill_name(skill_name):
            reloaded = self.store.load_skill(skill_name)
            if reloaded:
                self._runner.reload_spec(reloaded)
        return saved

    def inspect_board_text(
        self,
        board_roi: Optional[list[float]] = None,
        rows: int = 7,
        cols: int = 7,
    ) -> dict[str, Any]:
        """Return a tiny ~100-byte symbolic Match-3 board matrix + best local swap (0 image tokens)."""
        raw = (
            self.adb_driver.capture_frame()
            if (self.input_backend == "adb" and self.adb_driver and self.adb_driver.is_available())
            else self.capture_fn()
        )
        if raw is None or raw.size == 0:
            return {"ok": False, "error": "Capture unavailable."}
        if self.input_backend != "adb":
            vp = TargetWindowFinder.find_window(
                title_regex="LDPlayer",
                process_names=["dnplayer.exe"],
                preferred_child_class="RenderWindow",
            ) or TargetWindowFinder.get_foreground_viewport()
            if vp is not None:
                raw = crop_frame_to_viewport(raw, vp)
        canon = resize_canonical(raw, DEFAULT_CANONICAL_WIDTH)
        roi_t = (
            (float(board_roi[0]), float(board_roi[1]), float(board_roi[2]), float(board_roi[3]))
            if board_roi and len(board_roi) == 4
            else (0.04, 0.44, 0.96, 0.89)
        )
        analyzer = Match3BoardAnalyzer(board_roi=roi_t, rows=rows, cols=cols)
        grid, conf = analyzer.parse_board(canon)
        best = analyzer.find_best_swap(grid)
        return {
            "ok": True,
            "confidence": round(conf, 3),
            "board": analyzer.format_text_board(grid),
            "best_move": best.to_dict() if best else None,
        }

    def handle_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Unified dispatcher called by `ActionExecutor` for skill & memory tools."""
        if name == "start_learning":
            return self.start_learning(
                skill_name=str(args.get("skill_name") or "custom-skill"),
                goal=str(args.get("goal") or ""),
                target_app=str(args.get("target_app") or "LDPlayer"),
            )
        if name == "stop_learning":
            return self.stop_learning(discard=bool(args.get("discard", False)))
        if name == "save_skill":
            return self.save_skill(
                skill_name=str(args.get("skill_name") or "custom-skill"),
                goal_summary=str(args.get("goal_summary") or ""),
                app_match_title=str(args.get("app_match_title") or "LDPlayer"),
                states_json=str(args.get("states_json") or ""),
                popups_json=str(args.get("popups_json") or ""),
                match3_json=str(args.get("match3_json") or ""),
                notes=str(args.get("notes") or ""),
            )
        if name == "list_skills":
            return {
                "ok": True,
                "profile_hash": self.store.profile_hash,
                "skills": self.store.list_skills(),
            }
        if name == "read_skill":
            loaded = self.store.load_skill(str(args.get("skill_name") or ""))
            if not loaded:
                return {"ok": False, "error": "Skill not found."}
            return {
                "ok": True,
                "skill_id": (loaded.get("meta") or {}).get("skill_id"),
                "markdown": (loaded.get("raw") or "")[:3500],
            }
        if name == "run_skill":
            return self.run_skill(
                skill_name=str(args.get("skill_name") or ""),
                max_cycles=int(args.get("max_cycles", 50)),
                max_minutes=float(args.get("max_minutes", 120.0)),
                backend=args.get("backend"),
            )
        if name == "control_skill":
            return self.control_skill(
                action=str(args.get("action") or "status"),
                reason=str(args.get("reason") or ""),
            )
        if name == "patch_skill":
            return self.patch_skill(
                skill_name=str(args.get("skill_name") or ""),
                kind=str(args.get("kind") or "note"),
                entry_id=str(args.get("id") or "entry"),
                x=float(args["x"]) if "x" in args and args["x"] is not None else None,
                y=float(args["y"]) if "y" in args and args["y"] is not None else None,
                note=str(args.get("note") or ""),
                reason=str(args.get("reason") or ""),
            )
        if name == "save_memory":
            return self.store.save_memory(
                str(args.get("entry") or ""),
                replace=bool(args.get("replace", False)),
            )
        if name == "read_memory":
            return {
                "ok": True,
                "profile_hash": self.store.profile_hash,
                "memory": self.store.read_memory(),
            }
        if name == "set_input_backend":
            return self.set_input_backend(str(args.get("backend") or "windows"))
        if name == "inspect_board":
            return self.inspect_board_text(
                board_roi=args.get("board_roi"),
                rows=int(args.get("rows", 7)),
                cols=int(args.get("cols", 7)),
            )
        return {"ok": False, "error": f"Unknown skill tool: {name}"}
