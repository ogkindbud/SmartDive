#!/usr/bin/env python3
"""Optional LDPlayer / Android ADB capture & input driver for SmartDive.

Provides background-safe Android emulator capture (`adb exec-out screencap -p`)
and input injection (`tap`, `swipe`, `keyevent`, `text`) using LDPlayer's bundled
`adb.exe` (or `adb` on PATH).

Benefits when enabled (`"input_backend": "adb"` in `config.json` or via tool):
- Does not hijack the user's Windows mouse cursor during repeating game grinds.
- Bypasses Windows UIPI elevation mismatches, DPI scaling, and focus stealing.
- Captures the exact Android framebuffer directly with zero desktop clutter.

Zero extra Python dependencies: uses stdlib `subprocess` + `cv2.imdecode` (no PIL).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

LOGGER = logging.getLogger("smartdive.adb")

DEFAULT_LDPLAYER_ADB_PATHS: tuple[str, ...] = (
    r"C:\LDPlayer\LDPlayer9\adb.exe",
    r"C:\LDPlayer\LDPlayer4.0\adb.exe",
    r"C:\LDPlayer\LDPlayer3.0\adb.exe",
    r"D:\LDPlayer\LDPlayer9\adb.exe",
    r"C:\Program Files\LDPlayer\LDPlayer9\adb.exe",
)

# Safe Android KEYCODE mapping for press_key
ANDROID_KEYCODES: dict[str, int] = {
    "escape": 4,      # KEYCODE_BACK
    "esc": 4,
    "back": 4,
    "home": 3,        # KEYCODE_HOME
    "enter": 66,      # KEYCODE_ENTER
    "return": 66,
    "space": 62,      # KEYCODE_SPACE
    "tab": 61,        # KEYCODE_TAB
    "backspace": 67,  # KEYCODE_DEL
    "delete": 112,    # KEYCODE_FORWARD_DEL
    "up": 19,         # KEYCODE_DPAD_UP
    "down": 20,       # KEYCODE_DPAD_DOWN
    "left": 21,       # KEYCODE_DPAD_LEFT
    "right": 22,      # KEYCODE_DPAD_RIGHT
}

_WM_SIZE_RE = re.compile(r"(\d+)\s*x\s*(\d+)")


def discover_adb_binary(explicit_path: Optional[str] = None) -> Optional[str]:
    """Locate `adb.exe` / `adb`, preferring explicit config, then LDPlayer installs, then PATH."""
    if explicit_path:
        p = Path(str(explicit_path).strip())
        if p.is_file():
            return str(p)

    env_path = os.environ.get("SMARTDIVE_ADB_PATH") or os.environ.get("ADB_PATH")
    if env_path:
        p = Path(env_path.strip())
        if p.is_file():
            return str(p)

    for candidate in DEFAULT_LDPLAYER_ADB_PATHS:
        if Path(candidate).is_file():
            return candidate

    on_path = shutil.which("adb")
    if on_path:
        return on_path
    return None


def _subprocess_creationflags() -> int:
    if os.name == "nt":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return 0


class ADBDriver:
    """Thread-safe optional LDPlayer / Android ADB driver."""

    def __init__(
        self,
        adb_path: Optional[str] = None,
        serial: Optional[str] = None,
        timeout_s: float = 5.0,
        log_event: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._explicit_adb_path = (adb_path or "").strip() or None
        self._adb_bin: Optional[str] = discover_adb_binary(self._explicit_adb_path)
        self._explicit_serial: Optional[str] = (serial or "").strip() or None
        self._serial: Optional[str] = self._explicit_serial
        self.timeout_s: float = max(1.0, float(timeout_s))
        self._log_event = log_event
        self._lock = threading.RLock()
        self._cached_size: Optional[tuple[int, int]] = None
        self._last_size_ts: float = 0.0

    def _log(self, msg: str) -> None:
        LOGGER.info(msg)
        if callable(self._log_event):
            try:
                self._log_event(msg)
            except Exception:
                pass

    @property
    def adb_path(self) -> Optional[str]:
        with self._lock:
            if not self._adb_bin:
                self._adb_bin = discover_adb_binary(self._explicit_adb_path)
            return self._adb_bin

    @property
    def serial(self) -> Optional[str]:
        with self._lock:
            return self._serial

    def _run(
        self,
        args: list[str],
        *,
        use_serial: bool = True,
        binary: bool = False,
        timeout_s: Optional[float] = None,
    ) -> subprocess.CompletedProcess[Any]:
        adb_bin = self.adb_path
        if not adb_bin:
            raise FileNotFoundError(
                "adb.exe not found (install LDPlayer or set adb_path in config.json)."
            )
        cmd: list[str] = [adb_bin]
        if use_serial:
            ser = self._serial or self.detect_device()
            if ser:
                cmd.extend(["-s", ser])
        cmd.extend(args)
        return subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout_s or self.timeout_s,
            check=False,
            creationflags=_subprocess_creationflags(),
            text=not binary,
        )

    def list_devices(self) -> list[str]:
        """Return online ADB device serials (e.g. ['emulator-5554'])."""
        with self._lock:
            if not self.adb_path:
                return []
            try:
                proc = self._run(["devices"], use_serial=False, timeout_s=3.0)
            except Exception as exc:
                LOGGER.warning("ADB devices probe failed: %s", exc)
                return []
            if proc.returncode != 0:
                return []
            serials: list[str] = []
            for raw_line in str(proc.stdout or "").splitlines():
                line = raw_line.strip()
                if not line or line.lower().startswith("list of devices"):
                    continue
                parts = line.split()
                if len(parts) >= 2 and parts[1] == "device":
                    serials.append(parts[0])
            return serials

    def detect_device(self) -> Optional[str]:
        """Resolve and cache an active ADB device serial (preferring emulators)."""
        with self._lock:
            if self._explicit_serial:
                self._serial = self._explicit_serial
                return self._serial
            devices = self.list_devices()
            if not devices:
                self._serial = None
                return None
            # Prefer LDPlayer / local emulator serials
            for dev in devices:
                if dev.startswith("emulator-") or dev.startswith("127.0.0.1:"):
                    self._serial = dev
                    return dev
            self._serial = devices[0]
            return self._serial

    def is_available(self) -> bool:
        """Return True if adb binary exists and an online device/emulator is attached."""
        return bool(self.adb_path and self.detect_device())

    def status_dict(self) -> dict[str, Any]:
        devices = self.list_devices() if self.adb_path else []
        serial = self._serial or (devices[0] if devices else None)
        return {
            "adb_found": bool(self.adb_path),
            "adb_path": self.adb_path,
            "connected": bool(serial and serial in devices),
            "serial": serial,
            "devices": devices,
            "screen_size": self._cached_size,
        }

    def get_screen_size(self, force_refresh: bool = False) -> Optional[tuple[int, int]]:
        """Query Android framebuffer dimensions via `adb shell wm size`."""
        with self._lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._cached_size is not None
                and (now - self._last_size_ts) < 15.0
            ):
                return self._cached_size
            try:
                proc = self._run(["shell", "wm", "size"], timeout_s=3.0)
            except Exception as exc:
                LOGGER.warning("ADB wm size failed: %s", exc)
                return self._cached_size
            if proc.returncode != 0:
                return self._cached_size
            # Prefer Override size if present, else Physical size
            lines = [ln.strip() for ln in str(proc.stdout or "").splitlines() if ln.strip()]
            chosen: Optional[tuple[int, int]] = None
            for line in lines:
                m = _WM_SIZE_RE.search(line)
                if m:
                    w, h = int(m.group(1)), int(m.group(2))
                    if w > 0 and h > 0:
                        chosen = (w, h)
                        if "override" in line.lower():
                            break
            if chosen is not None:
                self._cached_size = chosen
                self._last_size_ts = now
            return self._cached_size

    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture current Android display as a BGR numpy array via `adb exec-out screencap -p`."""
        with self._lock:
            try:
                proc = self._run(
                    ["exec-out", "screencap", "-p"],
                    binary=True,
                    timeout_s=max(4.0, self.timeout_s),
                )
            except Exception as exc:
                LOGGER.warning("ADB screencap failed: %s", exc)
                return None
            if proc.returncode != 0 or not proc.stdout:
                return None
            raw = bytes(proc.stdout)
            if len(raw) < 64:
                return None
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                return None
            h, w = frame.shape[:2]
            if w > 0 and h > 0:
                self._cached_size = (w, h)
                self._last_size_ts = time.monotonic()
            return frame

    def _to_android_pixels(
        self, x: float, y: float, normalized: bool = True
    ) -> tuple[int, int]:
        size = self.get_screen_size()
        if size is None:
            frame = self.capture_frame()
            if frame is not None:
                size = (int(frame.shape[1]), int(frame.shape[0]))
        if size is None:
            return max(0, int(round(x))), max(0, int(round(y)))
        w, h = size
        if normalized:
            nx = min(1000.0, max(0.0, float(x)))
            ny = min(1000.0, max(0.0, float(y)))
            px = int(round((nx * float(w)) / 1000.0))
            py = int(round((ny * float(h)) / 1000.0))
        else:
            px = int(round(x))
            py = int(round(y))
        return min(max(0, px), max(0, w - 1)), min(max(0, py), max(0, h - 1))

    def tap(self, x: float, y: float, *, normalized: bool = True) -> dict[str, Any]:
        """Inject a single Android touch tap via ADB."""
        with self._lock:
            px, py = self._to_android_pixels(x, y, normalized=normalized)
            self._log(f"ADB_TAP input=({x}, {y}) -> android=({px}, {py})")
            proc = self._run(["shell", "input", "tap", str(px), str(py)])
            if proc.returncode != 0:
                err = str(proc.stderr or proc.stdout or "adb tap failed").strip()
                raise RuntimeError(err)
            return {
                "ok": True,
                "backend": "adb",
                "action": "click",
                "x": px,
                "y": py,
                "input_x": x,
                "input_y": y,
            }

    def swipe(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration_ms: int = 220,
        *,
        normalized: bool = True,
    ) -> dict[str, Any]:
        """Inject an Android touch swipe/drag via ADB (ideal for Match-3 gems)."""
        with self._lock:
            px1, py1 = self._to_android_pixels(x1, y1, normalized=normalized)
            px2, py2 = self._to_android_pixels(x2, y2, normalized=normalized)
            dur = max(60, min(3000, int(duration_ms)))
            self._log(
                f"ADB_SWIPE ({px1},{py1}) -> ({px2},{py2}) duration={dur}ms"
            )
            proc = self._run(
                [
                    "shell",
                    "input",
                    "swipe",
                    str(px1),
                    str(py1),
                    str(px2),
                    str(py2),
                    str(dur),
                ]
            )
            if proc.returncode != 0:
                err = str(proc.stderr or proc.stdout or "adb swipe failed").strip()
                raise RuntimeError(err)
            return {
                "ok": True,
                "backend": "adb",
                "action": "drag",
                "x1": px1,
                "y1": py1,
                "x2": px2,
                "y2": py2,
                "duration_ms": dur,
            }

    def keyevent(self, key: str) -> dict[str, Any]:
        """Send an allowlisted Android keyevent (e.g., `escape`/`back`, `enter`, `home`)."""
        norm = str(key or "").strip().lower()
        code = ANDROID_KEYCODES.get(norm)
        if code is None:
            raise ValueError(f"Unsupported ADB key: {key}")
        with self._lock:
            self._log(f"ADB_KEYEVENT key={norm} code={code}")
            proc = self._run(["shell", "input", "keyevent", str(code)])
            if proc.returncode != 0:
                err = str(proc.stderr or proc.stdout or "adb keyevent failed").strip()
                raise RuntimeError(err)
            return {"ok": True, "backend": "adb", "action": "press_key", "key": norm, "keycode": code}

    def input_text(self, text: str) -> dict[str, Any]:
        """Type safe ASCII text into the active Android field via ADB."""
        clean = str(text or "")
        # Android `input text` treats %s as space and rejects shell metacharacters unless escaped
        safe = re.sub(r"[^A-Za-z0-9 _.\-@:/+,!?]", "", clean).replace(" ", "%s")
        with self._lock:
            self._log(f"ADB_TEXT len={len(clean)}")
            proc = self._run(["shell", "input", "text", safe])
            if proc.returncode != 0:
                err = str(proc.stderr or proc.stdout or "adb input text failed").strip()
                raise RuntimeError(err)
            return {"ok": True, "backend": "adb", "action": "type_text", "length": len(clean)}
