"""SmartDive voice gate, microphone streamer, and async desktop action executor.

Provides:
- Configuration loading (`DEFAULT_CONFIG`, `load_config`)
- Dynamic wake-word and stop-phrase detection (`match_wake_phrase`, `is_stop_phrase`)
- Zero-API-cost local wake gate with auto-sleep (`LocalWakeGate`)
- Real-time 16 kHz mono PCM microphone streamer (`VoiceStreamer`)
- Non-blocking Gemini Live tool declarations & desktop action executor
  (`get_tool_declarations`, `ActionExecutor`)
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from google.genai import types

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - optional runtime dependency fallback
    sd = None

try:
    import pyautogui

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.02
except Exception:  # pragma: no cover - headless fallback
    pyautogui = None


DEFAULT_CONFIG: dict[str, Any] = {
    "version": "1.0.1",
    "assistant_name": "SmartDive",
    "model": "gemini-live-1",
    "api_version": "v1beta",
    "media_resolution": "low",
    "thinking_level": "minimal",
    "frame_max_dim": 768,
    "patch_max_dim": 384,
    "jpeg_quality_iframe": 62,
    "jpeg_quality_patch": 55,
    "min_diff_ratio": 0.015,
    "canvas_min_diff_ratio": 0.06,
    "canvas_iframe_cooldown_seconds": 6.0,
    "desktop_frame_cooldown_seconds": 2.0,
    "window_switch_cooldown_seconds": 2.0,
    "canvas_dhash_threshold": 8,
    "silence_sleep_seconds": 15,
    "uia_poll_interval_ms": 250,
    "iframe_interval_seconds": 45,
    "taskbar_mask_px": 48,
    "sample_rate": 16000,
    "compression_trigger_tokens": 24000,
    "compression_target_tokens": 12000,
    "resume_handle_ttl_seconds": 3000,
    "max_tool_rounds": 40,
    "input_backend": "windows",
    "adb_path": "",
    "adb_serial": "",
    "skills_dir": "skills",
    "state_dir": "state",
    "log_file": "smartdive.log",
    "studioui_url": "http://127.0.0.1:3333/api/status",
}

ALLOWED_PRESS_KEYS: frozenset[str] = frozenset(
    {
        "escape",
        "esc",
        "back",
        "enter",
        "return",
        "space",
        "tab",
        "backspace",
        "delete",
        "home",
        "up",
        "down",
        "left",
        "right",
        "pageup",
        "pagedown",
    }
)

SKILL_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "start_learning",
        "stop_learning",
        "save_skill",
        "list_skills",
        "read_skill",
        "run_skill",
        "control_skill",
        "patch_skill",
        "list_characters",
        "select_character",
        "update_character_profile",
        "save_memory",
        "read_memory",
        "set_input_backend",
        "inspect_board",
    }
)

# Tools that move/click the visible pointer and must emit pointer_dock when done
POINTER_ACTION_TOOLS: frozenset[str] = frozenset(
    {
        "move_mouse",
        "click",
        "drag",
        "click_sequence",
    }
)

# Tools that mutate screen state and warrant a single post-action settled screenshot
# (excludes move_mouse and wait to avoid redundant screenshots; those return WHEN_IDLE)
VISUAL_ACTION_TOOLS: frozenset[str] = frozenset(
    {
        "click",
        "drag",
        "click_sequence",
        "scroll",
        "type_text",
        "press_key",
        "observe_screen",
    }
)

RISKY_DESKTOP_CONTROL_RE = re.compile(
    r"\b(?:pay(?:\s+now)?|purchase|buy(?:\s+now)?|checkout|place\s+order|"
    r"delete|remove\s+all|erase|format|uninstall|send\s+money|transfer|"
    r"confirm\s+payment|confirm\s+purchase|authorize\s+payment)\b",
    re.IGNORECASE,
)

EmitEvent = Callable[[str, dict[str, Any]], None]

_STOP_LEADIN = r"(?:(?:ok(?:ay)?|alright|wait|please)[\s,!.?]+){0,2}"
_STOP_TARGET = (
    r"(?:\s+(?:listening|grinding|playing|running|recording|clicking|swiping|"
    r"now|it|all|everything|the\s+(?:game|grind|skill|bot|loop|macro|script)))?"
)
_PURE_STOP_PORTABLE_RE = re.compile(
    rf"^(?!don'?t\b|do\s+not\b|never\b){_STOP_LEADIN}"
    rf"(?:stop{_STOP_TARGET}(?:[\s,!.?]+stop{_STOP_TARGET}){{0,3}}"
    rf"|emergency\s+stop|abort(?:\s+(?:grind|skill|now))?)"
    rf"(?:[\s,!.?]+please)?$",
    re.IGNORECASE,
)

_NEGATED_STOP_RE = re.compile(
    r"\b(?:don'?t|do\s+not|never|not)\s+(?:ever\s+)?stop\b",
    re.IGNORECASE,
)

_GENERIC_HEY_STOP_RE = re.compile(
    r"^(?:hey|hi|ok(?:ay)?)[\s,!.:;-]+"
    r"(?!don'?t\b|do\s+not\b|never\b)"
    r"[A-Za-z0-9][A-Za-z0-9_-]*(?:[\s_-]+[A-Za-z0-9][A-Za-z0-9_-]*){0,2}"
    r"[\s,!.:;-]+(?P<rest>.+)$",
    re.IGNORECASE,
)


def _normalize_name(assistant_name: Optional[str]) -> str:
    if isinstance(assistant_name, str) and assistant_name.strip():
        return assistant_name.strip()
    return DEFAULT_CONFIG["assistant_name"]


def load_config(
    path: str | Path = "config.json",
    name_override: Optional[str] = None,
) -> dict[str, Any]:
    """Load SmartDive JSON config, merging over `DEFAULT_CONFIG`.

    Resolves relative paths against CWD first and then the repository root
    (directory containing this file). Falls back gracefully to `DEFAULT_CONFIG`
    if the file is missing or unreadable.
    """
    cfg: dict[str, Any] = dict(DEFAULT_CONFIG)

    if path:
        candidate = Path(path)
        if not candidate.exists() and not candidate.is_absolute():
            repo_candidate = Path(__file__).resolve().parent / candidate
            if repo_candidate.exists():
                candidate = repo_candidate
        if candidate.exists():
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for key, value in raw.items():
                        if value is not None:
                            cfg[key] = value
            except (OSError, ValueError, TypeError):
                pass

    if isinstance(name_override, str) and name_override.strip():
        cfg["assistant_name"] = name_override.strip()

    cfg["assistant_name"] = _normalize_name(cfg.get("assistant_name"))
    return cfg


def build_system_instruction(
    assistant_name: str = "SmartDive",
    screen_size: Optional[tuple[int, int]] = None,
    memory_context: Optional[str] = None,
) -> str:
    """Build the Gemini Live system instruction injecting `assistant_name` and pinned memory."""
    name = _normalize_name(assistant_name)
    size_note = (
        f" The user's display is {screen_size[0]}x{screen_size[1]} pixels."
        if screen_size and len(screen_size) == 2
        else ""
    )
    base = (
        f"You are {name}, a real-time Windows desktop & Android emulator (LDPlayer) voice and vision assistant.{size_note} "
        "COORDINATE SYSTEM: ALL (x, y) coordinates passed to `move_mouse`, `click`, `drag`, `click_sequence`, "
        "and `patch_skill` MUST be normalized integers on a 0 to 1000 grid where (0, 0) is top-left and (1000, 1000) is bottom-right "
        "of the active screen or cropped game viewport shown to you. "
        "ACTION EXECUTION: When the user asks you to act (click, swipe/drag gems, play a game, open an app), "
        "call the appropriate tool immediately without narrating first. Use `drag` to swipe Match-3 gems, "
        "`click_sequence` to batch multiple taps, and `wait` (with `wait_for_settle=true`) while animations play. "
        "CONTINUOUS TASKS: When the user asks you to play or keep grinding a game, DO NOT stop after one move and say 'your turn' — "
        "keep taking the next step (or start a saved local skill via `run_skill`) until the task finishes or the user says 'Stop'. "
        "WATCH & LEARN SKILLS & CHARACTERS: When the user says they will show you repeating moves or teach you a game/workflow, "
        "call `start_learning(skill_name, goal, target_app)` immediately and stay brief while they demonstrate. "
        "When they finish, call `stop_learning`, summarize what you learned, and call `save_skill` to persist `skill.md` "
        "(which runs locally at 0 image tokens via `run_skill`). "
        "When the user chooses a character to grind (e.g. a wrestler in WWE Champions), call `select_character(skill_name, character_name)` "
        "FIRST to check if we have a saved profile from previous sessions, then call `run_skill(skill_name, character_name=...)`. "
        "Use `update_character_profile` if the user coaches preferred colors or finisher order, and `save_memory` for general rules. "
        "When patching an unknown benign popup during escalation, ALWAYS call `patch_skill` BEFORE clicking to dismiss it so the template captures the popup itself. "
        "When a game like WWE Champions is running, use `inspect_board` for a lightweight text gem matrix instead of asking for extra screenshots. "
        "SAFETY: Never click real-money purchase/store buttons, and never attempt to solve or bypass CAPTCHA, anti-bot, or human-verification challenges — "
        "always pause (`control_skill(action='pause')` if grinding) and alert the user to handle those manually. "
        'If the user says "Stop", immediately stop speaking and stop all actions.'
    )
    if memory_context and str(memory_context).strip():
        return f"{base}\n\n{str(memory_context).strip()}"
    return base


def _split_name_tokens(assistant_name: str) -> list[str]:
    """Split CamelCase, hyphenated, underscored, and multi-word assistant names."""
    cleaned = _normalize_name(assistant_name)
    spaced = re.sub(r"[-_\s]+", " ", cleaned)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", spaced)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    tokens = [tok for tok in spaced.split() if tok]
    return tokens or [DEFAULT_CONFIG["assistant_name"]]


def _build_name_regex(assistant_name: str) -> re.Pattern[str]:
    tokens = _split_name_tokens(assistant_name)
    name_body = r"[\s\-_]*".join(re.escape(tok) for tok in tokens)
    return re.compile(
        rf"^[^\w]*(?:(?:hey|hi|ok(?:ay)?)[\s,!.:;-]+)?(?:{name_body})(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


def _strip_outer_punctuation(text: str) -> str:
    return re.sub(r"^[\s\.,!?;:\-–—\"'¡¿]+|[\s\.,!?;:\-–—\"'¡¿]+$", "", text or "")


def _is_pure_stop(text: str) -> bool:
    stripped = _strip_outer_punctuation(text)
    if not stripped:
        return False
    return bool(_PURE_STOP_PORTABLE_RE.match(stripped))


def is_stop_phrase(text: str, assistant_name: Optional[str] = None) -> bool:
    """Return True if `text` is a spoken/typed stop command (rejecting negations & media phrases)."""
    if not isinstance(text, str) or not text.strip():
        return False

    if len(text) > 160 or _NEGATED_STOP_RE.search(text):
        return False

    if _is_pure_stop(text):
        return True

    target_name = _normalize_name(assistant_name)
    pattern = _build_name_regex(target_name)
    match = pattern.match(text)
    if match:
        remainder = text[match.end() :]
        if _is_pure_stop(remainder):
            return True

    # Also recognize "hey <any assistant name>, stop" when caller didn't pass assistant_name
    stripped = _strip_outer_punctuation(text)
    generic = _GENERIC_HEY_STOP_RE.match(stripped)
    if generic and _is_pure_stop(generic.group("rest")):
        return True

    return False


def match_wake_phrase(text: str, assistant_name: str = "SmartDive") -> dict[str, Any]:
    """Dynamically match `'Hey <assistant_name>'` or `'<assistant_name>'`.

    Case-insensitive, punctuation-tolerant, and CamelCase-aware (e.g., `SmartDive`
    matches `"SmartDive"`, `"Smart Dive"`, `"Hey SmartDive"`, `"Hey, Smart Dive!"`,
    and `"Hey Smart-Dive open notepad"`).
    """
    if not isinstance(text, str) or not text.strip():
        return {"matched": False, "after": "", "only_name": False, "is_stop": False}

    target_name = _normalize_name(assistant_name)
    pattern = _build_name_regex(target_name)
    match = pattern.match(text)

    if not match:
        return {
            "matched": False,
            "after": "",
            "only_name": False,
            "is_stop": is_stop_phrase(text, target_name),
        }

    raw_after = text[match.end() :]
    after = re.sub(r"^[\s,.:;!?–—-]+", "", raw_after).strip()
    only_name = after == ""
    stop = _is_pure_stop(after) if after else False

    return {
        "matched": True,
        "after": after,
        "only_name": only_name,
        "is_stop": stop,
    }


def compute_pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute normalized RMS in [0.0, 1.0] for little-endian int16 PCM audio."""
    if not pcm_bytes:
        return 0.0
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return 0.0
    samples = np.frombuffer(pcm_bytes[:usable], dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    return min(1.0, max(0.0, rms))


class LocalWakeGate:
    """Local wake-word gate keeping idle audio off the Gemini API (0 API cost).

    States:
    - `"idle"`: audio stays local; `process_audio_chunk` always returns False.
    - `"listening"`: audio streams to Gemini Live until spoken `"Stop"` or
      `silence_sleep_seconds` of silence triggers auto-sleep.
    - `"paused"`: muted/paused; audio never streams.
    """

    def __init__(
        self,
        assistant_name: str = "SmartDive",
        silence_sleep_seconds: float = 15.0,
        sample_rate: int = 16000,
        emit_event: Optional[EmitEvent] = None,
        local_transcriber: Optional[Callable[[bytes], Optional[str]]] = None,
        vad_rms_threshold: float = 0.015,
        on_state_change: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.assistant_name: str = _normalize_name(assistant_name)
        self.silence_sleep_seconds: float = float(silence_sleep_seconds)
        self.sample_rate: int = int(sample_rate)
        self.emit_event: Optional[EmitEvent] = emit_event
        self.local_transcriber: Optional[Callable[[bytes], Optional[str]]] = local_transcriber
        self.vad_rms_threshold: float = float(vad_rms_threshold)
        self.on_state_change: Optional[Callable[[str, str], None]] = on_state_change

        self.state: str = "idle"
        self.voice_mode: str = "one_shot"
        self.last_speech_ts: float = 0.0

        self._speech_buffer = bytearray()
        self._in_speech: bool = False
        self._silence_chunks: int = 0
        self._end_silence_chunks: int = 10  # ~200 ms at 20 ms chunks
        self._min_speech_bytes: int = int(self.sample_rate * 2 * 0.20)
        self._max_buffer_bytes: int = int(self.sample_rate * 2 * 4.0)

    @property
    def is_active(self) -> bool:
        """Return True when the wake gate is actively listening/streaming."""
        return self.state == "listening"

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if callable(self.emit_event):
            try:
                self.emit_event(event_type, payload)
            except Exception:
                pass

    def _notify_state_change(self, new_state: str, reason: str) -> None:
        if callable(self.on_state_change):
            try:
                self.on_state_change(new_state, reason)
            except Exception:
                pass

    def _reset_local_buffer(self) -> None:
        self._speech_buffer.clear()
        self._in_speech = False
        self._silence_chunks = 0

    def set_assistant_name(self, name: str) -> None:
        if isinstance(name, str) and name.strip():
            self.assistant_name = name.strip()

    @staticmethod
    def normalize_mode(mode: Optional[str]) -> str:
        raw = str(mode or "").strip().lower()
        if raw in ("conversation", "continuous", "chat", "convo"):
            return "conversation"
        return "one_shot"

    def activate(self, bypass_wake: bool = True, mode: Optional[str] = None) -> None:
        self.voice_mode = self.normalize_mode(mode) if mode is not None else "one_shot"
        self.state = "listening"
        self.last_speech_ts = time.monotonic()
        self._reset_local_buffer()
        self._emit(
            "voice_state",
            {
                "state": "listening",
                "live": True,
                "mode": self.voice_mode,
                "bypass": bool(bypass_wake),
                "assistant_name": self.assistant_name,
            },
        )
        self._notify_state_change("listening", "bypass" if bypass_wake else "wake")

    def deactivate(self, reason: str = "stop", state_label: str = "standby") -> None:
        self.state = "idle"
        self._reset_local_buffer()
        self._emit(
            "voice_state",
            {
                "state": state_label,
                "live": False,
                "mode": self.voice_mode,
                "reason": reason,
                "assistant_name": self.assistant_name,
            },
        )
        self._notify_state_change("idle", reason)

    def pause(self) -> None:
        self.state = "paused"
        self._reset_local_buffer()
        self._emit(
            "voice_state",
            {
                "state": "paused",
                "live": False,
                "mode": self.voice_mode,
                "assistant_name": self.assistant_name,
            },
        )
        self._notify_state_change("paused", "pause")

    def should_stream(self) -> bool:
        return self.state == "listening"

    def process_transcript(self, text: str) -> dict[str, Any]:
        if self.state == "listening" and is_stop_phrase(text, self.assistant_name):
            self.deactivate("spoken_stop")
            return {"action": "stop"}

        if self.state == "idle":
            match = match_wake_phrase(text, self.assistant_name)
            if match["matched"]:
                self.activate(bypass_wake=False)
                return {"action": "wake", "after": match["after"]}

        if self.state == "listening" and isinstance(text, str) and text.strip():
            self.last_speech_ts = time.monotonic()

        return {"action": "none"}

    def _run_local_transcriber(self, segment_bytes: bytes) -> None:
        if not callable(self.local_transcriber):
            return
        try:
            transcript = self.local_transcriber(segment_bytes)
        except Exception:
            return
        if isinstance(transcript, str) and transcript.strip():
            self.process_transcript(transcript)

    def process_audio_chunk(self, pcm_bytes: bytes, rms: float) -> bool:
        if self.state == "paused":
            return False

        if self.state == "idle":
            if rms >= self.vad_rms_threshold:
                self._in_speech = True
                self._silence_chunks = 0
                if pcm_bytes:
                    self._speech_buffer.extend(pcm_bytes)
                if len(self._speech_buffer) >= self._max_buffer_bytes:
                    segment = bytes(self._speech_buffer)
                    self._reset_local_buffer()
                    self._run_local_transcriber(segment)
            elif self._in_speech:
                if pcm_bytes:
                    self._speech_buffer.extend(pcm_bytes)
                self._silence_chunks += 1
                if self._silence_chunks >= self._end_silence_chunks:
                    segment = bytes(self._speech_buffer)
                    self._reset_local_buffer()
                    if len(segment) >= self._min_speech_bytes:
                        self._run_local_transcriber(segment)
            # Zero API cost while idle: never stream an idle chunk.
            return False

        # state == "listening"
        now = time.monotonic()
        if rms >= self.vad_rms_threshold:
            self.last_speech_ts = now
            return True

        # Conversation mode stays continuously live until explicit stop/Mic/Esc.
        if self.voice_mode == "conversation":
            return True

        if now - self.last_speech_ts >= self.silence_sleep_seconds:
            self.deactivate("silence_timeout")
            return False

        return True


class VoiceStreamer:
    """Captures 16 kHz mono int16 microphone PCM and streams gated audio to Gemini Live."""

    def __init__(
        self,
        config: dict[str, Any],
        wake_gate: LocalWakeGate,
        emit_event: Optional[EmitEvent] = None,
    ) -> None:
        self.config: dict[str, Any] = dict(DEFAULT_CONFIG)
        if isinstance(config, dict):
            self.config.update(config)
        self.wake_gate: LocalWakeGate = wake_gate
        self.emit_event: Optional[EmitEvent] = emit_event
        self.sample_rate: int = int(self.config.get("sample_rate", 16000))
        self.blocksize: int = max(1, int(round(self.sample_rate * 0.02)))  # 320 at 16 kHz
        self._stream: Any = None
        self._last_level_emit: float = 0.0
        self._level_emit_interval: float = 1.0 / 18.0  # ~18 Hz (within 15-20 Hz)

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if callable(self.emit_event):
            try:
                self.emit_event(event_type, payload)
            except Exception:
                pass

    def _enqueue_chunk(
        self,
        audio_queue: asyncio.Queue[Any],
        item: tuple[bytes, float],
    ) -> None:
        try:
            if audio_queue.full():
                try:
                    audio_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            audio_queue.put_nowait(item)
        except Exception:
            pass

    def start(self, loop: asyncio.AbstractEventLoop, audio_queue: asyncio.Queue[Any]) -> bool:
        """Open and start the sounddevice InputStream safely."""
        if self._stream is not None:
            return True

        if sd is None:
            self._emit(
                "error",
                {"source": "voice_streamer", "message": "sounddevice is not available."},
            )
            return False

        def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            del frames, time_info
            if status:
                # Non-fatal audio overflow/underflow; continue streaming cleanly.
                pass
            pcm_bytes = bytes(indata.tobytes())
            rms = compute_pcm16_rms(pcm_bytes)

            now = time.monotonic()
            if now - self._last_level_emit >= self._level_emit_interval:
                self._last_level_emit = now
                level = min(1.0, max(0.0, rms * 4.0))
                self._emit(
                    "audio_level",
                    {"level": round(level, 4), "state": self.wake_gate.state},
                )

            try:
                loop.call_soon_threadsafe(self._enqueue_chunk, audio_queue, (pcm_bytes, rms))
            except RuntimeError:
                pass

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.blocksize,
                callback=_callback,
            )
            self._stream.start()
            return True
        except Exception as exc:
            self._stream = None
            self._emit(
                "error",
                {"source": "voice_streamer", "message": f"Audio input error: {exc}"},
            )
            return False

    def stop(self) -> None:
        """Stop and close the microphone InputStream safely."""
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        try:
            stream.stop()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass

    async def run_standby(
        self,
        audio_queue: asyncio.Queue[Any],
        stop_event: asyncio.Event,
    ) -> None:
        """Consume local mic chunks in zero-API-cost standby without touching Gemini."""
        while not stop_event.is_set() and not self.wake_gate.is_active:
            try:
                item = await asyncio.wait_for(audio_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            if item is None:
                break
            pcm_bytes, rms = item
            # Process locally for wake-word detection; never transmits over network.
            self.wake_gate.process_audio_chunk(pcm_bytes, rms)

    async def stream_to_session(
        self,
        session: Any,
        audio_queue: asyncio.Queue[Any],
        stop_event: Optional[asyncio.Event] = None,
    ) -> None:
        """Consume `(pcm_bytes, rms)` chunks and send to Gemini Live only when wake gate is open."""
        mime_type = f"audio/pcm;rate={self.sample_rate}"
        while stop_event is None or not stop_event.is_set():
            try:
                if stop_event is not None:
                    item = await asyncio.wait_for(audio_queue.get(), timeout=0.25)
                else:
                    item = await audio_queue.get()
            except asyncio.TimeoutError:
                continue
            if item is None:
                break
            pcm_bytes, rms = item
            if self.wake_gate.process_audio_chunk(pcm_bytes, rms):
                await session.send_realtime_input(
                    audio=types.Blob(data=pcm_bytes, mime_type=mime_type)
                )


def get_tool_declarations() -> list[types.Tool]:
    """Return Gemini Live async tool declarations for desktop control, game swipes, skills & memory."""
    declarations = [
        types.FunctionDeclaration(
            name="move_mouse",
            description=(
                "Move the mouse cursor to normalized coordinates (x, y) on a 0 to 1000 grid "
                "(0=left/top, 1000=right/bottom)."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "x": types.Schema(
                        type=types.Type.INTEGER,
                        description="Normalized horizontal coordinate from 0 (left) to 1000 (right).",
                    ),
                    "y": types.Schema(
                        type=types.Type.INTEGER,
                        description="Normalized vertical coordinate from 0 (top) to 1000 (bottom).",
                    ),
                },
                required=["x", "y"],
            ),
        ),
        types.FunctionDeclaration(
            name="click",
            description=(
                'Click mouse button ("left", "right", "middle", or "double") at normalized '
                "coordinates (x, y) on a 0 to 1000 grid (0=left/top, 1000=right/bottom)."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "x": types.Schema(
                        type=types.Type.INTEGER,
                        description="Normalized horizontal coordinate from 0 (left) to 1000 (right).",
                    ),
                    "y": types.Schema(
                        type=types.Type.INTEGER,
                        description="Normalized vertical coordinate from 0 (top) to 1000 (bottom).",
                    ),
                    "button": types.Schema(
                        type=types.Type.STRING,
                        description='Mouse button action: "left", "right", "middle", or "double".',
                        enum=["left", "right", "middle", "double"],
                    ),
                },
                required=["x", "y"],
            ),
        ),
        types.FunctionDeclaration(
            name="drag",
            description=(
                "Drag/swipe smoothly from (x1, y1) to (x2, y2) on the 0 to 1000 grid. "
                "Use this for Match-3 gem swipes and Android touch scrolling in LDPlayer."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "x1": types.Schema(type=types.Type.INTEGER, description="Start X (0..1000)."),
                    "y1": types.Schema(type=types.Type.INTEGER, description="Start Y (0..1000)."),
                    "x2": types.Schema(type=types.Type.INTEGER, description="End X (0..1000)."),
                    "y2": types.Schema(type=types.Type.INTEGER, description="End Y (0..1000)."),
                    "duration_ms": types.Schema(
                        type=types.Type.INTEGER,
                        description="Swipe duration in milliseconds (default 220).",
                    ),
                    "button": types.Schema(
                        type=types.Type.STRING,
                        description='Mouse button: "left" or "right".',
                        enum=["left", "right"],
                    ),
                },
                required=["x1", "y1", "x2", "y2"],
            ),
        ),
        types.FunctionDeclaration(
            name="click_sequence",
            description=(
                "Execute a batch of clicks in sequence (up to 12 points) without waiting for roundtrips. "
                "Useful for multi-gem selection or multi-tap menus."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "points": types.Schema(
                        type=types.Type.ARRAY,
                        description="List of {x, y, delay_ms?} normalized points on 0..1000 grid.",
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "x": types.Schema(type=types.Type.INTEGER),
                                "y": types.Schema(type=types.Type.INTEGER),
                                "delay_ms": types.Schema(type=types.Type.INTEGER),
                            },
                            required=["x", "y"],
                        ),
                    ),
                    "button": types.Schema(
                        type=types.Type.STRING,
                        enum=["left", "right", "middle", "double"],
                    ),
                },
                required=["points"],
            ),
        ),
        types.FunctionDeclaration(
            name="scroll",
            description="Scroll the mouse wheel vertically (positive scrolls up, negative scrolls down).",
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "amount": types.Schema(
                        type=types.Type.INTEGER,
                        description="Scroll delta (positive up, negative down).",
                    ),
                },
                required=["amount"],
            ),
        ),
        types.FunctionDeclaration(
            name="type_text",
            description="Type text into the currently focused desktop or Android control.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "text": types.Schema(
                        type=types.Type.STRING,
                        description="Literal text string to type into the focused control.",
                    ),
                },
                required=["text"],
            ),
        ),
        types.FunctionDeclaration(
            name="press_key",
            description=(
                "Press an allowlisted key such as escape (Android Back), enter, space, tab, "
                "backspace, home, up, down, left, or right."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "key": types.Schema(
                        type=types.Type.STRING,
                        description="Key name (escape, enter, space, tab, backspace, home, up, down, left, right).",
                    ),
                },
                required=["key"],
            ),
        ),
        types.FunctionDeclaration(
            name="wait",
            description=(
                "Wait briefly for game animations, gem cascades, or loading screens to finish. "
                "Set wait_for_settle=true to return early once the screen stops moving."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "seconds": types.Schema(
                        type=types.Type.NUMBER,
                        description="Maximum seconds to wait (0.2 to 15.0).",
                    ),
                    "wait_for_settle": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="If true, wait until visual animations settle.",
                    ),
                },
                required=["seconds"],
            ),
        ),
        types.FunctionDeclaration(
            name="observe_screen",
            description="Request one fresh screenshot right now when you need to verify what is on screen.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "reason": types.Schema(type=types.Type.STRING, description="Short reason."),
                },
            ),
        ),
        types.FunctionDeclaration(
            name="inspect_board",
            description=(
                "Analyze a Match-3 gem board locally with OpenCV and return a compact text grid "
                "(R/B/G/Y/P/K/L) plus the highest-scoring swap with zero image tokens."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "rows": types.Schema(type=types.Type.INTEGER, description="Grid rows (default 7)."),
                    "cols": types.Schema(type=types.Type.INTEGER, description="Grid columns (default 7)."),
                },
            ),
        ),
        types.FunctionDeclaration(
            name="start_learning",
            description=(
                "Start Watch & Learn mode to record the user's clicks, drags, button templates, "
                "and spoken narration inside the target app (e.g. LDPlayer)."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "skill_name": types.Schema(type=types.Type.STRING, description="Short skill name, e.g. wwe-champions-grind."),
                    "goal": types.Schema(type=types.Type.STRING, description="What repeating workflow is being taught."),
                    "target_app": types.Schema(type=types.Type.STRING, description="Target app/window name (default LDPlayer)."),
                },
                required=["skill_name"],
            ),
        ),
        types.FunctionDeclaration(
            name="stop_learning",
            description="Stop Watch & Learn mode and return the recorded steps, templates, and inferred board ROI.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "discard": types.Schema(type=types.Type.BOOLEAN, description="True to discard recording."),
                },
            ),
        ),
        types.FunctionDeclaration(
            name="save_skill",
            description="Save or update a profile-scoped `skill.md` learned from user demonstration or coaching.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "skill_name": types.Schema(type=types.Type.STRING, description="Skill identifier."),
                    "goal_summary": types.Schema(type=types.Type.STRING, description="Clear summary of the repeating loop/strategy."),
                    "app_match_title": types.Schema(type=types.Type.STRING, description="Window title match (default LDPlayer)."),
                    "states_json": types.Schema(type=types.Type.STRING, description="Optional JSON array of state specs."),
                    "popups_json": types.Schema(type=types.Type.STRING, description="Optional JSON array of popup specs."),
                    "match3_json": types.Schema(type=types.Type.STRING, description="Optional JSON object for Match-3 board config."),
                    "notes": types.Schema(type=types.Type.STRING, description="Optional coaching note to append."),
                },
                required=["skill_name", "goal_summary"],
            ),
        ),
        types.FunctionDeclaration(
            name="list_skills",
            description="List saved skills in the current API-key profile.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="read_skill",
            description="Read the full markdown contents of a saved `skill.md`.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "skill_name": types.Schema(type=types.Type.STRING),
                },
                required=["skill_name"],
            ),
        ),
        types.FunctionDeclaration(
            name="run_skill",
            description=(
                "Start the local OpenCV autonomous grind runner for a saved `skill.md` "
                "(0 image tokens on known screens; pauses on human takeover, unknown popups, or verification)."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "skill_name": types.Schema(type=types.Type.STRING),
                    "max_cycles": types.Schema(type=types.Type.INTEGER, description="Max grind loops (default 50)."),
                    "max_minutes": types.Schema(type=types.Type.NUMBER, description="Max runtime minutes (default 120)."),
                    "backend": types.Schema(
                        type=types.Type.STRING,
                        description='Optional override: "windows" or "adb".',
                        enum=["windows", "adb"],
                    ),
                    "character_name": types.Schema(
                        type=types.Type.STRING,
                        description="Optional character name to load learned gem weights and finisher order.",
                    ),
                },
                required=["skill_name"],
            ),
        ),
        types.FunctionDeclaration(
            name="list_characters",
            description="List saved character profiles and past win/move records for a skill.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "skill_name": types.Schema(type=types.Type.STRING),
                },
                required=["skill_name"],
            ),
        ),
        types.FunctionDeclaration(
            name="select_character",
            description=(
                "Select a character to grind for a skill. Checks if this character was used before; "
                "loads learned gem priorities, finisher order, and match stats (or creates a starter profile)."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "skill_name": types.Schema(type=types.Type.STRING),
                    "character_name": types.Schema(type=types.Type.STRING),
                },
                required=["skill_name", "character_name"],
            ),
        ),
        types.FunctionDeclaration(
            name="update_character_profile",
            description=(
                "Update a character's preferred gem color weights, coaching notes, finisher order lock, "
                "or capture a ready-finisher button template at (finisher_x, finisher_y)."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "skill_name": types.Schema(type=types.Type.STRING),
                    "character_name": types.Schema(type=types.Type.STRING),
                    "preferred_colors_json": types.Schema(
                        type=types.Type.STRING,
                        description='Optional JSON map of gem weights e.g. {"K": 1.6, "P": 1.4}.',
                    ),
                    "note": types.Schema(type=types.Type.STRING),
                    "lock_order": types.Schema(type=types.Type.BOOLEAN),
                    "finisher_id": types.Schema(type=types.Type.STRING),
                    "finisher_x": types.Schema(type=types.Type.INTEGER),
                    "finisher_y": types.Schema(type=types.Type.INTEGER),
                },
                required=["skill_name", "character_name"],
            ),
        ),
        types.FunctionDeclaration(
            name="control_skill",
            description='Control the active local skill runner: "pause", "resume", "stop", or "status".',
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "action": types.Schema(
                        type=types.Type.STRING,
                        enum=["pause", "resume", "stop", "status"],
                    ),
                    "reason": types.Schema(type=types.Type.STRING),
                },
                required=["action"],
            ),
        ),
        types.FunctionDeclaration(
            name="patch_skill",
            description=(
                "Add a newly seen benign popup, state button, safety guard, or coaching note "
                "into an existing `skill.md` (crops a 64x64 template around x,y from the pre-click frame) "
                "and hot-reload. ALWAYS call this BEFORE clicking to dismiss a popup."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "skill_name": types.Schema(type=types.Type.STRING),
                    "kind": types.Schema(
                        type=types.Type.STRING,
                        enum=["popup", "state", "guard", "note"],
                    ),
                    "id": types.Schema(type=types.Type.STRING, description="Short rule ID, e.g. popup_claim."),
                    "x": types.Schema(type=types.Type.INTEGER, description="Normalized X (0..1000) for template crop."),
                    "y": types.Schema(type=types.Type.INTEGER, description="Normalized Y (0..1000) for template crop."),
                    "note": types.Schema(type=types.Type.STRING),
                    "reason": types.Schema(type=types.Type.STRING),
                },
                required=["skill_name", "kind", "id"],
            ),
        ),
        types.FunctionDeclaration(
            name="save_memory",
            description="Persist a durable user preference, game rule, or context note to profile-scoped `MEMORY.md`.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "entry": types.Schema(type=types.Type.STRING, description="Concise fact/rule to remember."),
                    "replace": types.Schema(type=types.Type.BOOLEAN, description="False to append (default)."),
                },
                required=["entry"],
            ),
        ),
        types.FunctionDeclaration(
            name="read_memory",
            description="Read persistent `MEMORY.md` for the current API-key profile.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="set_input_backend",
            description='Switch LDPlayer/desktop input backend between "windows" (visible mouse) and "adb" (background Android ADB).',
            behavior=types.Behavior.NON_BLOCKING,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "backend": types.Schema(type=types.Type.STRING, enum=["windows", "adb"]),
                },
                required=["backend"],
            ),
        ),
    ]
    return [types.Tool(function_declarations=declarations)]


def _get_focused_control_info() -> Optional[dict[str, str]]:
    """Best-effort optional UIA focus lookup (never fails if uiautomation is unavailable)."""
    try:
        import uiautomation as auto  # type: ignore

        with auto.UIAutomationInitializerInThread():
            ctrl = auto.GetFocusedControl()
            if ctrl is None:
                return None
            return {
                "name": str(getattr(ctrl, "Name", "") or ""),
                "control_type": str(getattr(ctrl, "ControlTypeName", "") or ""),
            }
    except Exception:
        return None


class ActionExecutor:
    """Executes Gemini Live desktop, ADB, and skill tool calls on worker threads."""

    def __init__(
        self,
        emit_event: Optional[EmitEvent] = None,
        screen_size: Optional[tuple[int, int]] = None,
        normalized_coords: bool = True,
        move_duration: float = 0.08,
        post_click_hold: float = 0.08,
        log_event: Optional[Callable[[str], None]] = None,
        adb_driver: Any = None,
        input_backend_getter: Optional[Callable[[], str]] = None,
        viewport_getter: Optional[Callable[[], Optional[tuple[int, int, int, int]]]] = None,
        skill_handler: Optional[Callable[[str, dict[str, Any]], dict[str, Any]]] = None,
        abort_checker: Optional[Callable[[], bool]] = None,
        settle_waiter: Optional[Callable[[float], dict[str, Any]]] = None,
    ) -> None:
        self.emit_event: Optional[EmitEvent] = emit_event
        self.screen_size: Optional[tuple[int, int]] = screen_size
        self.normalized_coords: bool = bool(normalized_coords)
        self.move_duration: float = max(0.0, float(move_duration))
        self.post_click_hold: float = max(0.0, float(post_click_hold))
        self.log_event: Optional[Callable[[str], None]] = log_event
        self.adb_driver: Any = adb_driver
        self.input_backend_getter = input_backend_getter
        self.viewport_getter = viewport_getter
        self.skill_handler = skill_handler
        self.abort_checker = abort_checker
        self.settle_waiter = settle_waiter
        if pyautogui is not None:
            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.01

    def _log(self, message: str) -> None:
        if callable(self.log_event):
            try:
                self.log_event(message)
            except Exception:
                pass

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if callable(self.emit_event):
            try:
                self.emit_event(event_type, payload)
            except Exception:
                pass

    def _use_adb(self) -> bool:
        if self.adb_driver is None:
            return False
        backend = "windows"
        if callable(self.input_backend_getter):
            try:
                backend = str(self.input_backend_getter() or "windows").strip().lower()
            except Exception:
                backend = "windows"
        return backend == "adb" and bool(self.adb_driver.is_available())

    def _is_aborted(self) -> bool:
        if callable(self.abort_checker):
            try:
                return bool(self.abort_checker())
            except Exception:
                return False
        return False

    def _get_bounds(self) -> Optional[tuple[int, int]]:
        bounds = self.screen_size
        if bounds is None and pyautogui is not None:
            try:
                size = pyautogui.size()
                bounds = (int(size.width), int(size.height))
            except Exception:
                bounds = None
        return bounds

    def _to_screen_pixels(self, x: float, y: float) -> tuple[int, int]:
        # If an active viewport crop (e.g. LDPlayer RenderWindow) is bound, map 0..1000 into it!
        if self.normalized_coords and callable(self.viewport_getter):
            try:
                vp = self.viewport_getter()
            except Exception:
                vp = None
            if vp is not None and len(vp) == 4 and vp[2] > 0 and vp[3] > 0:
                vx, vy, vw, vh = vp
                nx = min(1000.0, max(0.0, float(x)))
                ny = min(1000.0, max(0.0, float(y)))
                px = vx + int(round((nx * float(vw - 1)) / 1000.0))
                py = vy + int(round((ny * float(vh - 1)) / 1000.0))
                # Avoid pyautogui (0,0) corner failsafe crash
                if px == 0 and py == 0:
                    px, py = 2, 2
                return px, py

        bounds = self._get_bounds()
        if bounds is None:
            return max(2, int(round(x))), max(2, int(round(y)))
        width, height = bounds
        if self.normalized_coords:
            nx = min(1000.0, max(0.0, float(x)))
            ny = min(1000.0, max(0.0, float(y)))
            px = int(round((nx * float(width)) / 1000.0))
            py = int(round((ny * float(height)) / 1000.0))
        else:
            px = int(round(x))
            py = int(round(y))
        cx = min(max(0, px), max(0, width - 1))
        cy = min(max(0, py), max(0, height - 1))
        if cx == 0 and cy == 0 and width > 2 and height > 2:
            cx, cy = 2, 2
        return cx, cy

    def _clamp_coords(self, x: int, y: int) -> tuple[int, int]:
        return self._to_screen_pixels(x, y)

    def _run_move_mouse(self, x: float, y: float) -> dict[str, Any]:
        if pyautogui is None:
            raise RuntimeError("pyautogui is not available.")
        cx, cy = self._to_screen_pixels(x, y)
        self._log(f"ACTION move_mouse: input=({x}, {y}) -> pixels=({cx}, {cy}) screen={self._get_bounds()}")
        self._emit("pointer_move", {"x": cx, "y": cy, "normalized": False})
        pyautogui.moveTo(cx, cy, duration=self.move_duration)
        if self.post_click_hold > 0:
            time.sleep(min(0.15, self.post_click_hold))
        return {
            "ok": True,
            "action": "move_mouse",
            "input_x": x,
            "input_y": y,
            "x": cx,
            "y": cy,
        }

    def run_click_raw_pixels(self, px: float, py: float, button: str = "left") -> dict[str, Any]:
        """Direct desktop-pixel click helper used by local `SkillRunner`."""
        if pyautogui is None:
            raise RuntimeError("pyautogui is not available.")
        btn = (button or "left").strip().lower()
        cx, cy = max(2, int(round(px))), max(2, int(round(py)))
        self._emit("pointer_move", {"x": cx, "y": cy, "normalized": False})
        pyautogui.moveTo(cx, cy, duration=min(0.06, self.move_duration))
        self._emit("pointer_click", {"x": cx, "y": cy, "normalized": False, "button": btn})
        if btn == "double":
            pyautogui.doubleClick(cx, cy)
        else:
            pyautogui.click(cx, cy, button=btn)
        return {"ok": True, "action": "click", "x": cx, "y": cy, "button": btn}

    def run_drag_raw_pixels(
        self,
        px1: float,
        py1: float,
        px2: float,
        py2: float,
        duration_ms: int = 200,
        button: str = "left",
    ) -> dict[str, Any]:
        """Direct desktop-pixel smooth drag/swipe helper used by local `SkillRunner`."""
        if pyautogui is None:
            raise RuntimeError("pyautogui is not available.")
        x1, y1 = max(2, int(round(px1))), max(2, int(round(py1)))
        x2, y2 = max(2, int(round(px2))), max(2, int(round(py2)))
        dur_s = max(0.08, min(2.5, float(duration_ms) / 1000.0))
        btn = "right" if str(button or "left").strip().lower() == "right" else "left"
        self._emit("pointer_move", {"x": x1, "y": y1, "normalized": False})
        pyautogui.moveTo(x1, y1, duration=min(0.05, self.move_duration))
        self._emit("pointer_click", {"x": x1, "y": y1, "normalized": False, "button": btn})
        pyautogui.mouseDown(x=x1, y=y1, button=btn)
        try:
            tween = getattr(pyautogui, "easeInOutQuad", None)
            if callable(tween):
                pyautogui.moveTo(x2, y2, duration=dur_s, tween=tween)
            else:
                pyautogui.moveTo(x2, y2, duration=dur_s)
            self._emit("pointer_move", {"x": x2, "y": y2, "normalized": False})
        finally:
            pyautogui.mouseUp(x=x2, y=y2, button=btn)
        return {
            "ok": True,
            "action": "drag",
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "duration_ms": int(duration_ms),
        }

    def _check_risky_desktop_control_at(self, px: int, py: int) -> Optional[str]:
        """Inspect UIA control at (px, py) on normal desktop windows to block risky pay/delete/send clicks."""
        # Skip inside bound emulator viewports or ADB (governed by game safety guards instead)
        if self._use_adb():
            return None
        if callable(self.viewport_getter):
            try:
                if self.viewport_getter() is not None:
                    return None
            except Exception:
                pass
        try:
            import uiautomation as auto  # type: ignore

            with auto.UIAutomationInitializerInThread():
                ctrl = auto.ControlFromPoint(int(px), int(py))
                if ctrl is None:
                    return None
                label = str(getattr(ctrl, "Name", "") or "").strip()
                if label and RISKY_DESKTOP_CONTROL_RE.search(label):
                    return label
        except Exception:
            pass
        return None

    def _run_click(self, x: float, y: float, button: str = "left") -> dict[str, Any]:
        btn = (button or "left").strip().lower()
        if btn not in {"left", "right", "middle", "double"}:
            raise ValueError(f"Unsupported mouse button: {button}")
        if self._use_adb():
            res = self.adb_driver.tap(x, y, normalized=self.normalized_coords)
            if btn == "double":
                time.sleep(0.08)
                self.adb_driver.tap(x, y, normalized=self.normalized_coords)
            return res

        if pyautogui is None:
            raise RuntimeError("pyautogui is not available.")
        cx, cy = self._to_screen_pixels(x, y)
        risky_label = self._check_risky_desktop_control_at(cx, cy)
        if risky_label:
            reason = f"Blocked click on risky desktop control '{risky_label}' — user approval required."
            self._log(f"SAFETY_BLOCK click: {reason}")
            self._emit("skill_escalation", {"skill_id": "desktop", "kind": "approval", "reason": reason})
            return {"ok": False, "blocked": True, "requires_approval": True, "error": reason}
        self._log(
            f"ACTION click({btn}): input=({x}, {y}) -> pixels=({cx}, {cy}) screen={self._get_bounds()}"
        )
        self._emit("pointer_move", {"x": cx, "y": cy, "normalized": False})
        pyautogui.moveTo(cx, cy, duration=self.move_duration)
        self._emit("pointer_click", {"x": cx, "y": cy, "normalized": False, "button": btn})
        if btn == "double":
            pyautogui.doubleClick(cx, cy)
        else:
            pyautogui.click(cx, cy, button=btn)
        if self.post_click_hold > 0:
            time.sleep(self.post_click_hold)
        return {
            "ok": True,
            "action": "click",
            "input_x": x,
            "input_y": y,
            "x": cx,
            "y": cy,
            "button": btn,
        }

    def _run_drag(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration_ms: int = 220,
        button: str = "left",
    ) -> dict[str, Any]:
        dur_ms = max(60, min(3000, int(duration_ms)))
        if self._use_adb():
            return self.adb_driver.swipe(
                x1, y1, x2, y2, duration_ms=dur_ms, normalized=self.normalized_coords
            )
        px1, py1 = self._to_screen_pixels(x1, y1)
        px2, py2 = self._to_screen_pixels(x2, y2)
        self._log(
            f"ACTION drag({button}): ({x1},{y1})->({x2},{y2}) pixels=({px1},{py1})->({px2},{py2}) dur={dur_ms}ms"
        )
        return self.run_drag_raw_pixels(px1, py1, px2, py2, duration_ms=dur_ms, button=button)

    def _run_click_sequence(
        self,
        points: list[dict[str, Any]],
        button: str = "left",
    ) -> dict[str, Any]:
        if not isinstance(points, list) or not points:
            return {"ok": False, "error": "click_sequence requires a non-empty points list."}
        capped = points[:12]
        executed = 0
        for idx, pt in enumerate(capped):
            if self._is_aborted():
                return {"ok": False, "aborted": True, "executed": executed}
            if not isinstance(pt, dict) or "x" not in pt or "y" not in pt:
                continue
            self._run_click(float(pt["x"]), float(pt["y"]), button=button)
            executed += 1
            if idx + 1 < len(capped):
                delay_ms = int(pt.get("delay_ms", 90))
                delay_s = max(0.02, min(2.0, delay_ms / 1000.0))
                time.sleep(delay_s)
        return {"ok": True, "action": "click_sequence", "executed": executed}

    def _run_scroll(self, amount: int) -> dict[str, Any]:
        if self._use_adb():
            # Emulate vertical scroll via Android swipe in middle of screen
            dy = 220 if int(amount) > 0 else -220
            return self.adb_driver.swipe(500, 500, 500, 500 + dy, duration_ms=260, normalized=True)
        if pyautogui is None:
            raise RuntimeError("pyautogui is not available.")
        self._log(f"ACTION scroll: amount={int(amount)}")
        pyautogui.scroll(int(amount))
        return {"ok": True, "action": "scroll", "amount": int(amount)}

    def _run_type_text(self, text: str) -> dict[str, Any]:
        if self._use_adb():
            return self.adb_driver.input_text(text)
        if pyautogui is None:
            raise RuntimeError("pyautogui is not available.")
        focus_info = _get_focused_control_info()
        self._log(f"ACTION type_text: len={len(text)} focused={focus_info}")
        pyautogui.write(text, interval=0.01)
        result: dict[str, Any] = {"ok": True, "action": "type_text", "length": len(text)}
        if focus_info is not None:
            result["focused"] = focus_info
        return result

    def _run_press_key(self, key: str) -> dict[str, Any]:
        norm = str(key or "").strip().lower()
        if norm not in ALLOWED_PRESS_KEYS:
            raise ValueError(f"Key '{key}' is not on the allowlist.")
        if self._use_adb():
            return self.adb_driver.keyevent(norm)
        if pyautogui is None:
            raise RuntimeError("pyautogui is not available.")
        py_key = "esc" if norm in ("escape", "back") else ("enter" if norm == "return" else norm)
        self._log(f"ACTION press_key: key={py_key}")
        pyautogui.press(py_key)
        return {"ok": True, "action": "press_key", "key": py_key}

    def _run_wait(self, seconds: float, wait_for_settle: bool = True) -> dict[str, Any]:
        clamped = max(0.2, min(15.0, float(seconds)))
        if wait_for_settle and callable(self.settle_waiter):
            return self.settle_waiter(clamped)
        deadline = time.monotonic() + clamped
        while time.monotonic() < deadline:
            if self._is_aborted():
                return {"ok": False, "action": "wait", "aborted": True}
            time.sleep(0.05)
        return {"ok": True, "action": "wait", "waited_s": round(clamped, 2)}

    async def execute_tool_call(
        self, call: Any, *, dock_after: bool = True
    ) -> types.FunctionResponse:
        """Dispatch a single Gemini Live tool call on a worker thread."""
        call_id = getattr(call, "id", None)
        name = str(getattr(call, "name", "") or "")
        raw_args = getattr(call, "args", None)
        args: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}
        self._log(f"TOOL_CALL id={call_id} name={name} args={args}")

        dock_reason = "action_complete"
        is_skill_tool = name in SKILL_TOOL_NAMES
        try:
            if is_skill_tool:
                if callable(self.skill_handler):
                    result = await asyncio.to_thread(self.skill_handler, name, args)
                else:
                    result = {"ok": False, "error": "Skill manager is not initialized."}
            elif name == "move_mouse":
                result = await asyncio.to_thread(
                    self._run_move_mouse,
                    float(args["x"]),
                    float(args["y"]),
                )
            elif name == "click":
                result = await asyncio.to_thread(
                    self._run_click,
                    float(args["x"]),
                    float(args["y"]),
                    str(args.get("button", "left")),
                )
            elif name == "drag":
                result = await asyncio.to_thread(
                    self._run_drag,
                    float(args["x1"]),
                    float(args["y1"]),
                    float(args["x2"]),
                    float(args["y2"]),
                    int(args.get("duration_ms", 220)),
                    str(args.get("button", "left")),
                )
            elif name == "click_sequence":
                result = await asyncio.to_thread(
                    self._run_click_sequence,
                    list(args.get("points") or []),
                    str(args.get("button", "left")),
                )
            elif name == "scroll":
                result = await asyncio.to_thread(
                    self._run_scroll,
                    int(args["amount"]),
                )
            elif name == "type_text":
                result = await asyncio.to_thread(
                    self._run_type_text,
                    str(args.get("text", "")),
                )
            elif name == "press_key":
                result = await asyncio.to_thread(
                    self._run_press_key,
                    str(args.get("key", "")),
                )
            elif name == "wait":
                result = await asyncio.to_thread(
                    self._run_wait,
                    float(args.get("seconds", 1.5)),
                    bool(args.get("wait_for_settle", True)),
                )
            elif name == "observe_screen":
                result = {"ok": True, "action": "observe_screen", "reason": str(args.get("reason", ""))}
            else:
                result = {"ok": False, "error": f"Unknown tool: {name}"}
        except Exception as exc:
            dock_reason = "action_error"
            result = {"ok": False, "error": str(exc)}
            self._log(f"TOOL_ERROR id={call_id} name={name} error={exc}")
        finally:
            if dock_after and name in POINTER_ACTION_TOOLS:
                self._emit("pointer_dock", {"reason": dock_reason})

        self._log(f"TOOL_RESULT id={call_id} name={name} result={result}")
        # Return WHEN_IDLE for any tool that does NOT trigger a post-action screenshot
        # (skill/memory/character tools, move_mouse, wait) so Gemini continues cleanly with 0 image tokens.
        scheduling = (
            types.FunctionResponseScheduling.SILENT
            if name in VISUAL_ACTION_TOOLS
            else types.FunctionResponseScheduling.WHEN_IDLE
        )
        return types.FunctionResponse(
            id=call_id,
            name=name,
            response=result,
            scheduling=scheduling,
        )

    async def handle_tool_calls(
        self,
        session: Any,
        tool_call: Any,
    ) -> list[types.FunctionResponse]:
        """Execute all `tool_call.function_calls` and send tool responses."""
        calls = list(getattr(tool_call, "function_calls", None) or [])
        if not calls:
            return []

        responses: list[types.FunctionResponse] = []
        had_error = False
        touched_pointer = False
        try:
            for call in calls:
                cname = str(getattr(call, "name", "") or "")
                if cname in POINTER_ACTION_TOOLS:
                    touched_pointer = True
                resp = await self.execute_tool_call(call, dock_after=False)
                responses.append(resp)
                if isinstance(resp.response, dict) and not resp.response.get("ok", True):
                    had_error = True
        finally:
            if touched_pointer:
                self._emit(
                    "pointer_dock",
                    {"reason": "action_error" if had_error else "action_complete"},
                )

        await session.send_tool_response(function_responses=responses)
        return responses
