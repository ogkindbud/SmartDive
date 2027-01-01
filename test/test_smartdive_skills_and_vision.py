#!/usr/bin/env python3
"""Unit tests for SmartDive capture stability, canvas throttling, ADB option, Match-3 parser & skill.md."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cv2
import numpy as np

import smartdive_adb
import smartdive_skills
import smartdive_stream
import smartdive_voice


class FakeGDI:
    def __init__(self, fail_once: bool = True) -> None:
        self.calls = 0
        self.fail_once = fail_once
        self.closed = False
        self.frame = np.full((120, 160, 3), 42, dtype=np.uint8)

    def grab(self):
        self.calls += 1
        if self.fail_once and self.calls == 2:
            return None
        return self.frame.copy()

    def close(self) -> None:
        self.closed = True


class FakeADBDriver:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def is_available(self) -> bool:
        return True

    def status_dict(self):
        return {"connected": True, "serial": "emulator-5554"}

    def tap(self, x, y, normalized=True):
        self.calls.append(("tap", x, y, normalized))
        return {"ok": True, "backend": "adb", "action": "click", "x": int(x), "y": int(y)}

    def swipe(self, x1, y1, x2, y2, duration_ms=220, normalized=True):
        self.calls.append(("swipe", x1, y1, x2, y2, duration_ms, normalized))
        return {"ok": True, "backend": "adb", "action": "drag", "duration_ms": duration_ms}

    def keyevent(self, key):
        self.calls.append(("keyevent", key))
        return {"ok": True, "backend": "adb", "action": "press_key", "key": key}

    def input_text(self, text):
        self.calls.append(("text", text))
        return {"ok": True, "backend": "adb", "action": "type_text", "length": len(text)}


class CaptureAndVisionTests(unittest.TestCase):
    def test_gdi_transient_none_does_not_drop_to_synthetic(self) -> None:
        cap = smartdive_stream.ScreenCapturer.__new__(smartdive_stream.ScreenCapturer)
        cap._lock = threading.RLock()
        cap.backend = "win32_gdi"
        cap._dxgi_cam = None
        cap._gdi = FakeGDI(fail_once=True)
        cap._synthetic = None
        cap._last_frame = np.full((120, 160, 3), 42, dtype=np.uint8)
        cap._dxgi_consecutive_none = 0
        cap._gdi_consecutive_none = 0
        cap._last_recovery_attempt_ts = 0.0
        cap._prefer_dxgi = False

        # Call 1 succeeds, Call 2 returns None transiently -> must stay on win32_gdi, NOT synthetic!
        f1, unch1 = cap.grab()
        self.assertEqual(f1.shape, (120, 160, 3))
        self.assertFalse(unch1)
        self.assertEqual(cap.backend, "win32_gdi")

        with mock.patch.object(smartdive_stream, "Win32GDICapturer", return_value=FakeGDI(fail_once=False)):
            f2, unch2 = cap.grab()
        self.assertEqual(f2.shape, (120, 160, 3))
        self.assertTrue(unch2)
        self.assertEqual(cap.backend, "win32_gdi")

    def test_capturer_concurrent_grab_is_thread_safe(self) -> None:
        cap = smartdive_stream.ScreenCapturer.__new__(smartdive_stream.ScreenCapturer)
        cap._lock = threading.RLock()
        cap.backend = "synthetic"
        cap._dxgi_cam = None
        cap._gdi = None
        cap._synthetic = smartdive_stream.SyntheticCapturer(320, 180)
        cap._last_frame = None
        cap._dxgi_consecutive_none = 0
        cap._gdi_consecutive_none = 0
        cap._last_recovery_attempt_ts = time.monotonic() + 999.0
        cap._prefer_dxgi = False

        errors: list[Exception] = []

        def worker():
            try:
                for _ in range(25):
                    frame, _ = cap.grab()
                    assert frame.shape == (180, 320, 3)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_delta_vision_canvas_throttling_stops_1fps_flood(self) -> None:
        cfg = {
            "frame_max_dim": 512,
            "canvas_min_diff_ratio": 0.06,
            "canvas_iframe_cooldown_seconds": 6.0,
            "canvas_dhash_threshold": 6,
            "iframe_interval_seconds": 60.0,
        }
        eng = smartdive_stream.DeltaVisionEngine(cfg)
        base = np.zeros((300, 400, 3), dtype=np.uint8)

        # Initial baseline -> 1 iframe
        p0 = eng.process_frame(base, hwnd=101, uia_element_count=1, now=10.0)
        self.assertIsNotNone(p0)
        assert p0 is not None
        self.assertEqual(p0.reason, "initial_baseline")

        # Small 3% gem shimmer diff on canvas -> SKIPPED (0 bytes!)
        shimmer = base.copy()
        shimmer[10:40, 10:120] = (0, 200, 255)  # ~2.75% of 300x400
        p1 = eng.process_frame(shimmer, hwnd=101, uia_element_count=1, now=11.0)
        self.assertIsNone(p1)

        # Big 40% animation diff STILL inside 6s cooldown -> SKIPPED!
        big = base.copy()
        big[20:220, 20:280] = (200, 80, 250)
        p2 = eng.process_frame(big, hwnd=101, uia_element_count=1, now=13.0)
        self.assertIsNone(p2)

        # Genuine screen change AFTER 6s cooldown -> 1 canvas_state_change iframe
        p3 = eng.process_frame(big, hwnd=101, uia_element_count=1, now=17.5)
        self.assertIsNotNone(p3)
        assert p3 is not None
        self.assertEqual(p3.reason, "canvas_state_change")


class SkillStoreAndMatch3Tests(unittest.TestCase):
    def test_profile_hash_and_skill_md_roundtrip(self) -> None:
        h1 = smartdive_skills.derive_profile_hash("test-key-alpha-123")
        h2 = smartdive_skills.derive_profile_hash("test-key-beta-456")
        self.assertEqual(len(h1), 16)
        self.assertNotEqual(h1, h2)
        self.assertNotIn("alpha", h1)

        with tempfile.TemporaryDirectory() as td:
            store = smartdive_skills.SkillStore(base_dir=td, api_key="test-key-alpha-123")
            mres = store.save_memory("Always tap charged finisher 1 before swiping gems.")
            self.assertTrue(mres["ok"])
            self.assertIn("finisher 1", store.read_memory())

            sres = store.save_skill(
                "wwe-champions-grind",
                {
                    "meta": {
                        "name": "WWE Champions Grind",
                        "app_match": {
                            "process_names": ["dnplayer.exe"],
                            "title_regex": "LDPlayer",
                        },
                    },
                    "goal": "Loop WWE Champions matches automatically.",
                    "popups": [{"id": "ok_btn", "priority": 90, "template": "templates/ok.png"}],
                    "states": [{"id": "rematch", "priority": 80, "anchors": []}],
                    "match3": {"enabled": True, "board_roi": [0.05, 0.45, 0.95, 0.90]},
                    "notes": ["Prefer red and loot matches."],
                },
            )
            self.assertTrue(sres["ok"])
            loaded = store.load_skill("wwe-champions-grind")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["meta"]["skill_id"], "wwe-champions-grind")
            self.assertTrue(loaded["match3"]["enabled"])

            pinned = store.build_pinned_context(
                window_title="LDPlayer-9",
                process_name="dnplayer.exe",
                rolling_summary="user: grind wwe champions",
            )
            self.assertIn("PERSISTENT MEMORY", pinned)
            self.assertIn("ACTIVE SKILL MATCH: wwe-champions-grind", pinned)
            self.assertIn("RECENT CONVERSATION SUMMARY", pinned)

    def test_match3_board_parser_and_4match_solver(self) -> None:
        # Build a clean synthetic 7x7 BGR board inside a 420x700 viewport
        # BGR approximations for R, B, G, Y, P, K
        bgr_map = {
            "R": (20, 20, 230),
            "B": (230, 80, 20),
            "G": (40, 210, 40),
            "Y": (20, 225, 235),
            "P": (210, 40, 175),
            "K": (30, 30, 30),
        }
        # Design a board with NO existing 3-matches, and a single 4-match created by swapping (2,3) <-> (3,3)
        layout = [
            list("BGPYKBG"),
            list("PKBGYPK"),
            list("GRRB R G".replace(" ", "")),  # row 2: G R R B R G ? -> fix 7 cols below
            list("YKP R YPK".replace(" ", "")),
            list("BGPYKBG"),
            list("PKBGYPK"),
            list("GBYKGBY"),
        ]
        layout = [
            ["B", "G", "P", "Y", "K", "B", "G"],
            ["P", "K", "B", "G", "Y", "P", "K"],
            ["G", "R", "R", "B", "R", "G", "Y"],  # swap (2,3)='B' with (3,3)='R' -> R R R R at cols 1..4!
            ["Y", "K", "P", "R", "Y", "P", "B"],
            ["B", "G", "Y", "K", "B", "G", "P"],
            ["P", "K", "B", "G", "P", "K", "Y"],
            ["G", "B", "Y", "P", "K", "G", "B"],
        ]

        vp = np.full((700, 420, 3), 15, dtype=np.uint8)
        roi = (0.05, 0.40, 0.95, 0.90)
        x0, y0 = int(roi[0] * 420), int(roi[1] * 700)
        x1, y1 = int(roi[2] * 420), int(roi[3] * 700)
        cw = (x1 - x0) / 7.0
        ch = (y1 - y0) / 7.0
        for r in range(7):
            for c in range(7):
                cx0, cy0 = int(x0 + c * cw) + 2, int(y0 + r * ch) + 2
                cx1, cy1 = int(x0 + (c + 1) * cw) - 2, int(y0 + (r + 1) * ch) - 2
                vp[cy0:cy1, cx0:cx1] = bgr_map[layout[r][c]]

        analyzer = smartdive_skills.Match3BoardAnalyzer(board_roi=roi, rows=7, cols=7)
        grid, conf = analyzer.parse_board(vp)
        self.assertGreaterEqual(conf, 0.99)
        self.assertEqual(grid, layout)

        text_grid = analyzer.format_text_board(grid)
        self.assertLess(len(text_grid), 120)

        move = analyzer.find_best_swap(grid)
        self.assertIsNotNone(move)
        assert move is not None
        self.assertEqual(move.color, "R")
        self.assertEqual(move.match_len, 4)
        self.assertEqual({(move.r1, move.c1), (move.r2, move.c2)}, {(2, 3), (3, 3)})

    def test_skill_runner_guard_pauses_without_clicking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td)
            tdir = sdir / "templates"
            tdir.mkdir(parents=True, exist_ok=True)

            # Create synthetic frame with a distinct high-contrast checkerboard patch for the guard
            frame = np.full((400, 768, 3), 25, dtype=np.uint8)
            patch = np.zeros((64, 64, 3), dtype=np.uint8)
            patch[0:32, 0:32] = (0, 255, 255)
            patch[32:64, 32:64] = (255, 0, 255)
            patch[12:52, 20:44] = (50, 200, 50)
            frame[150:214, 300:364] = patch
            cv2.imwrite(str(tdir / "guard_verify.png"), patch)

            clicks: list[tuple] = []
            events: list[tuple] = []
            spec = {
                "meta": {"skill_id": "test-guard"},
                "guards": [
                    {
                        "id": "verification_prompt",
                        "template": "templates/guard_verify.png",
                        "roi": [0.2, 0.2, 0.7, 0.7],
                        "threshold": 0.90,
                        "reason": "Verification prompt detected — human action required",
                    }
                ],
                "popups": [
                    {
                        "id": "ok_btn",
                        "template": "templates/guard_verify.png",
                        "roi": [0.2, 0.2, 0.7, 0.7],
                        "threshold": 0.80,
                    }
                ],
                "states": [],
                "match3": {"enabled": False},
            }
            runner = smartdive_skills.SkillRunner(
                spec,
                sdir,
                capture_fn=lambda: frame,
                click_fn=lambda x, y, b="left": clicks.append((x, y, b)) or {"ok": True},
                drag_fn=lambda *a: {"ok": True},
                emit_event=lambda ev, payload: events.append((ev, payload)),
            )
            acted = runner._step_once(frame)
            self.assertFalse(acted)
            self.assertEqual(clicks, [])
            self.assertEqual(runner.state, "paused")
            self.assertTrue(any(ev == "skill_escalation" and p.get("kind") == "guard" for ev, p in events))


class VoiceToolsAndConfigTests(unittest.TestCase):
    def test_live_config_includes_resumption_low_res_and_pinned_memory(self) -> None:
        cfg = smartdive_voice.load_config("config.json")
        self.assertEqual(cfg["media_resolution"], "low")
        self.assertEqual(cfg["frame_max_dim"], 768)
        self.assertEqual(cfg["input_backend"], "windows")

        live_cfg = smartdive_stream.build_live_connect_config(
            cfg,
            assistant_name="SmartDive",
            memory_context="[PERSISTENT MEMORY]\n- Prefer red gems",
            resume_handle="handle-abc-123",
        )
        self.assertIn("Prefer red gems", str(live_cfg.system_instruction))
        self.assertIsNotNone(live_cfg.session_resumption)
        self.assertEqual(live_cfg.session_resumption.handle, "handle-abc-123")
        tool_names = {
            d.name for t in live_cfg.tools for d in (t.function_declarations or [])
        }
        for required in (
            "drag",
            "click_sequence",
            "press_key",
            "wait",
            "observe_screen",
            "inspect_board",
            "start_learning",
            "stop_learning",
            "save_skill",
            "run_skill",
            "control_skill",
            "patch_skill",
            "save_memory",
            "read_memory",
            "set_input_backend",
        ):
            self.assertIn(required, tool_names)

    def test_action_executor_clamps_coords_maps_viewport_and_routes_adb(self) -> None:
        fake_adb = FakeADBDriver()
        backend = {"mode": "windows"}

        ex = smartdive_voice.ActionExecutor(
            screen_size=(2560, 1440),
            normalized_coords=True,
            adb_driver=fake_adb,
            input_backend_getter=lambda: backend["mode"],
            viewport_getter=lambda: (100, 50, 500, 800),
        )
        # Viewport mapping + strict clamping (1050 clamps to 1000, -10 clamps to 0)
        self.assertEqual(ex._to_screen_pixels(500, 500), (350, 450))
        self.assertEqual(ex._to_screen_pixels(1050, -10), (599, 50))

        # Switch to ADB mode -> routes click, drag, press_key to ADBDriver cleanly
        backend["mode"] = "adb"
        r1 = ex._run_click(500, 500, "left")
        r2 = ex._run_drag(200, 300, 400, 300, 210)
        r3 = ex._run_press_key("escape")
        self.assertEqual(r1["backend"], "adb")
        self.assertEqual(r2["backend"], "adb")
        self.assertEqual(r3["backend"], "adb")
        self.assertEqual([c[0] for c in fake_adb.calls], ["tap", "swipe", "keyevent"])

        # Async skill handler dispatch returns WHEN_IDLE
        seen = {}

        def _fake_skill_handler(name, args):
            seen[name] = args
            return {"ok": True}

        ex.skill_handler = _fake_skill_handler
        resp = asyncio.run(
            ex.execute_tool_call(
                SimpleNamespace(id="c1", name="save_memory", args={"entry": "Play red first"}),
                dock_after=False,
            )
        )
        self.assertTrue(resp.response["ok"])
        self.assertEqual(resp.scheduling, smartdive_voice.types.FunctionResponseScheduling.WHEN_IDLE)
        self.assertIn("save_memory", seen)


if __name__ == "__main__":
    unittest.main()
