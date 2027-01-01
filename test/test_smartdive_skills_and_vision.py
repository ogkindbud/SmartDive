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


class PQARegressionAndCharacterLearningTests(unittest.TestCase):
    def test_fake_popup_rejected_by_match3_verifier_and_no_blind_fallback_swipe(self) -> None:
        # A dark store popup with a bright banner must NEVER verify as a 7x7 gem board
        popup = np.full((700, 420, 3), 25, dtype=np.uint8)
        popup[280:620, 30:390] = (35, 35, 40)
        popup[350:430, 80:340] = (20, 180, 230)  # Gold "BUY NOW" banner

        analyzer = smartdive_skills.Match3BoardAnalyzer(board_roi=(0.05, 0.40, 0.95, 0.90))
        _, conf, diag = analyzer.parse_board_verified(popup)
        self.assertFalse(diag["verified"])
        self.assertEqual(conf, 0.0)

        # Even if match3.enabled=True with no battle_anchors, SkillRunner must NOT blindly swipe
        with tempfile.TemporaryDirectory() as td:
            drags: list[tuple] = []
            spec = {
                "meta": {"skill_id": "no-blind-swipe"},
                "guards": [],
                "popups": [],
                "states": [],
                "match3": {"enabled": True, "board_roi": [0.05, 0.40, 0.95, 0.90]},
            }
            runner = smartdive_skills.SkillRunner(
                spec,
                Path(td),
                capture_fn=lambda: popup,
                click_fn=lambda *a: {"ok": True},
                drag_fn=lambda *a: drags.append(a) or {"ok": True},
            )
            acted = runner._step_once(popup)
            self.assertFalse(acted)
            self.assertEqual(drags, [])

    def test_builtin_billing_sheet_guard_pauses_even_with_empty_guards(self) -> None:
        # Dark game background + bright white Google Play billing bottom sheet
        frame = np.full((700, 420, 3), 30, dtype=np.uint8)
        frame[455:700, :] = (250, 250, 250)
        events: list[tuple] = []
        with tempfile.TemporaryDirectory() as td:
            runner = smartdive_skills.SkillRunner(
                {"meta": {"skill_id": "g"}, "guards": [], "popups": [], "states": [], "match3": {"enabled": False}},
                Path(td),
                capture_fn=lambda: frame,
                click_fn=lambda *a: {"ok": True},
                drag_fn=lambda *a: {"ok": True},
                emit_event=lambda ev, payload: events.append((ev, payload)),
            )
            acted = runner._step_once(frame)
            self.assertFalse(acted)
            self.assertEqual(runner.state, "paused")
            self.assertTrue(any(ev == "skill_escalation" and p.get("kind") == "guard" for ev, p in events))

    def test_memory_and_rolling_summary_keep_newest_entries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = smartdive_skills.SkillStore(base_dir=td, api_key="key-newest-1")
            for i in range(1, 41):
                store.save_memory(f"Rule number {i:02d}: always do tactic {i:02d} cleanly during matches.")
            rolling = "\n".join(f"user: turn {i:02d} with extra context padding here" for i in range(1, 45))
            pinned = store.build_pinned_context(rolling_summary=rolling)
            self.assertIn("Rule number 40", pinned)
            self.assertIn("Rule number 35", pinned)
            self.assertNotIn("Rule number 01", pinned)
            self.assertIn("turn 44", pinned)
            self.assertNotIn("turn 01", pinned)

    def test_second_lesson_merges_stop_preserves_recording_and_empty_skill_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = smartdive_skills.SkillManager(
                skills_dir=td,
                api_key="key-merge-1",
                capture_fn=lambda: np.zeros((400, 768, 3), dtype=np.uint8),
                click_fn=lambda *a: {"ok": True},
                drag_fn=lambda *a: {"ok": True},
            )
            # Refuses to silently save an empty skill
            empty_res = mgr.save_skill("totally-empty", "nothing recorded")
            self.assertFalse(empty_res["ok"])

            # Save initial skill with 2 states + 1 coaching popup
            first = mgr.save_skill(
                "wwe-champions-grind",
                "Loop matches",
                states_json='[{"id":"s1","anchors":[],"action":{"type":"click_template_center"}},{"id":"s2","anchors":[],"action":{"type":"click_template_center"}}]',
                popups_json='[{"id":"coach_ok","template":"templates/ok.png"}]',
            )
            self.assertTrue(first["ok"])
            self.assertEqual(first["state_count"], 2)

            # Simulate a second recording with 1 new step, ended via abort_all("spoken_stop")!
            fake_rec = SimpleNamespace(
                is_recording=True,
                stop=lambda: {
                    "ok": True,
                    "skill_name": "wwe-champions-grind",
                    "recorded_at": time.monotonic(),
                    "templates_dir": str(mgr.store.templates_dir("wwe-champions-grind")),
                    "goal": "Add rematch button",
                    "target_window": {"title": "LDPlayer", "process_name": "dnplayer.exe"},
                    "step_count": 1,
                    "steps": [{"step_idx": 1, "kind": "click", "rel_x": 0.7, "rel_y": 0.8}],
                    "narration_summary": "tap rematch",
                    "inferred_board_roi": None,
                    "battle_anchors": [],
                    "draft_states": [{"id": "s3_rematch", "anchors": [], "action": {"type": "click_template_center"}, "counts_as_cycle": True}],
                },
            )
            mgr._recorder = fake_rec
            mgr.abort_all("spoken_stop")
            self.assertIsNotNone(mgr._last_recording)

            # Save under slightly different name -> resolves from recording AND merges with existing states & popups!
            second = mgr.save_skill("wwe-champions-grind", "Loop matches updated")
            self.assertTrue(second["ok"])
            self.assertEqual(second["state_count"], 3)
            self.assertEqual(second["popup_count"], 1)
            loaded = mgr.store.load_skill("wwe-champions-grind")
            assert loaded is not None
            self.assertTrue(any(s.get("counts_as_cycle") for s in loaded["states"]))

    def test_stop_learning_returns_compact_payload_while_save_skill_keeps_40_draft_states(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = smartdive_skills.SkillManager(
                skills_dir=td,
                api_key="key-compact-1",
                capture_fn=lambda: np.zeros((400, 768, 3), dtype=np.uint8),
                click_fn=lambda *a: {"ok": True},
                drag_fn=lambda *a: {"ok": True},
            )
            steps = [
                {
                    "step_idx": i + 1,
                    "kind": "click",
                    "rel_x": 0.5,
                    "rel_y": 0.5,
                    "screen_dhash": "a" * 16,
                    "template_file": f"templates/step_{i+1:02d}.png",
                    "template_dhash": "b" * 16,
                    "caused_transition": i % 5 == 0,
                    "narration": f"click {i+1}",
                }
                for i in range(40)
            ]
            draft_states = [
                {"id": f"st_{i+1:02d}", "anchors": [{"template": f"templates/step_{i+1:02d}.png"}]}
                for i in range(40)
            ]
            mgr._recorder = SimpleNamespace(
                is_recording=True,
                stop=lambda: {
                    "ok": True,
                    "skill_name": "big-demo",
                    "recorded_at": time.monotonic(),
                    "templates_dir": str(mgr.store.templates_dir("big-demo")),
                    "goal": "Big loop",
                    "target_window": {"title": "LDPlayer", "process_name": "dnplayer.exe"},
                    "step_count": 40,
                    "steps": steps,
                    "narration_summary": "demo",
                    "inferred_board_roi": None,
                    "battle_anchors": [],
                    "draft_states": draft_states,
                },
            )
            res = mgr.stop_learning()
            self.assertNotIn("draft_states", res)
            self.assertEqual(res["draft_state_count"], 40)
            self.assertEqual(res["omitted_steps"], 20)
            import json as _json
            self.assertLess(len(_json.dumps(res)), 2500)

            saved = mgr.save_skill("big-demo", "Save 40 states")
            self.assertTrue(saved["ok"])
            self.assertEqual(saved["state_count"], 40)

    def test_patch_skill_crops_pre_click_escalation_frame(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Escalation frame has bright GREEN popup; live post-click frame is SOLID RED
            esc_frame = np.full((432, 768, 3), (0, 220, 0), dtype=np.uint8)
            post_frame = np.full((432, 768, 3), (0, 0, 220), dtype=np.uint8)
            mgr = smartdive_skills.SkillManager(
                skills_dir=td,
                api_key="key-patch-1",
                capture_fn=lambda: post_frame,
                click_fn=lambda *a: {"ok": True},
                drag_fn=lambda *a: {"ok": True},
            )
            mgr.save_skill("wwe-grind", "test", states_json='[{"id":"s1","anchors":[]}]')
            mgr._handle_runner_escalation({"skill_id": "wwe-grind", "cycles": 1}, esc_frame)

            res = mgr.patch_skill("wwe-grind", "popup", "bonus_ok", x=500, y=500)
            self.assertTrue(res["ok"])
            tpl_path = mgr.store.templates_dir("wwe-grind") / "popup_bonus_ok.png"
            saved_img = cv2.imread(str(tpl_path), cv2.IMREAD_COLOR)
            self.assertIsNotNone(saved_img)
            # Mean BGR should be GREEN (from pre-click escalation frame), NOT RED!
            self.assertGreater(float(np.mean(saved_img[:, :, 1])), 180.0)
            self.assertLess(float(np.mean(saved_img[:, :, 2])), 40.0)

    def test_skill_runner_resume_preserves_escalation_counter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runner = smartdive_skills.SkillRunner(
                {"meta": {"skill_id": "esc-cap"}, "guards": [], "popups": [], "states": [], "match3": {"enabled": False}},
                Path(td),
                capture_fn=lambda: np.zeros((200, 200, 3), dtype=np.uint8),
                click_fn=lambda *a: {"ok": True},
                drag_fn=lambda *a: {"ok": True},
            )
            runner._consecutive_escalations = 2
            runner.resume()  # Default reset_escalations=False (used by Gemini control_skill)
            self.assertEqual(runner._consecutive_escalations, 2)
            runner.resume(reset_escalations=True)  # Explicit human resume
            self.assertEqual(runner._consecutive_escalations, 0)

    def test_character_profile_selection_outcome_tracking_and_adaptation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = smartdive_skills.SkillManager(
                skills_dir=td,
                api_key="key-char-1",
                capture_fn=lambda: np.zeros((400, 768, 3), dtype=np.uint8),
                click_fn=lambda *a: {"ok": True},
                drag_fn=lambda *a: {"ok": True},
            )
            mgr.save_skill("wwe-champions", "Grind matches", states_json='[{"id":"rematch","anchors":[]}]')

            # First time selecting Seth Rollins -> returning=False
            r1 = mgr.select_character("wwe-champions", "Seth Rollins")
            self.assertTrue(r1["ok"])
            self.assertFalse(r1["returning"])
            self.assertEqual(r1["preferred_colors"]["K"], 1.0)

            # Record a winning match where Black ('K') charged his finisher twice
            updated = mgr.store.record_character_match_outcome(
                "wwe-champions",
                "Seth Rollins",
                outcome="win",
                moves=6,
                duration_s=28.5,
                color_swaps={"K": 4, "B": 2},
                charge_hits_by_color={"K": 2},
                board_delta_by_color={"K": [0.25, 0.30], "B": [0.08]},
            )
            self.assertGreater(updated["preferred_colors"]["K"], 1.10)
            self.assertEqual(updated["stats"]["wins"], 1)
            self.assertTrue(mgr.store.runs_log_path("wwe-champions").is_file())

            # Selecting Seth Rollins again -> returning=True with boosted Black priority & pinned context
            r2 = mgr.select_character("wwe-champions", "Seth Rollins")
            self.assertTrue(r2["returning"])
            self.assertGreater(r2["preferred_colors"]["K"], 1.10)
            pinned = mgr.store.build_pinned_context(
                window_title="LDPlayer",
                active_character=mgr.active_character,
            )
            self.assertIn("ACTIVE CHARACTER: Seth Rollins", pinned)
            self.assertIn("1W/0L/0S", pinned)

    def test_adb_mode_suppresses_windows_uia_and_none_count_does_not_crash(self) -> None:
        runner = smartdive_stream.SmartDiveStreamRunner.__new__(smartdive_stream.SmartDiveStreamRunner)
        runner.config = {"input_backend": "adb", "uia_poll_interval_ms": 50}
        runner.skill_manager = SimpleNamespace(input_backend="adb", should_suppress_live_vision=lambda: False)
        runner._active_viewport_rect = None
        runner._shutdown_event = asyncio.Event()
        self.assertTrue(runner._should_suppress_windows_uia())

        # UIA unavailable -> uia_element_count is None -> must NOT raise TypeError!
        snap_none = smartdive_stream.UIASnapshot(
            hwnd=1, window_title="Desktop", elements={}, uia_element_count=None, uia_available=False
        )
        sent: list[Any] = []
        runner.uia_worker = SimpleNamespace(
            drain_diffs=lambda: ["[WINDOW Desktop]"],
            get_snapshot=lambda: snap_none,
        )

        class FakeSession:
            async def send_client_content(self, **kwargs):
                sent.append(kwargs)

        async def _run_brief():
            stop_ev = asyncio.Event()
            task = asyncio.create_task(runner._uia_sender_loop(FakeSession(), stop_ev))
            await asyncio.sleep(0.08)
            stop_ev.set()
            await task

        asyncio.run(_run_brief())
        # Suppressed in ADB mode AND zero TypeError on uia_element_count=None!
        self.assertEqual(sent, [])

    def test_delta_vision_window_switch_and_desktop_video_cooldowns(self) -> None:
        eng = smartdive_stream.DeltaVisionEngine(
            {
                "frame_max_dim": 512,
                "window_switch_cooldown_seconds": 2.0,
                "desktop_frame_cooldown_seconds": 2.0,
                "iframe_interval_seconds": 60.0,
            }
        )
        f1 = np.zeros((300, 400, 3), dtype=np.uint8)
        f2 = f1.copy()
        f2[20:140, 20:200] = (0, 255, 0)
        f3 = f2.copy()
        f3[140:240, 120:320] = (255, 0, 0)

        # Baseline at t=10
        p0 = eng.process_frame(f1, hwnd=101, uia_element_count=20, now=10.0)
        self.assertIsNotNone(p0)

        # Rapid desktop video/patch at t=10.5 and t=11.0 -> throttled by desktop_frame_cooldown_seconds!
        self.assertIsNone(eng.process_frame(f2, hwnd=101, uia_element_count=20, now=10.5))
        self.assertIsNone(eng.process_frame(f3, hwnd=101, uia_element_count=20, now=11.0))

        # Rapid window switch at t=11.2 -> throttled AND must NOT lose the switch!
        self.assertIsNone(eng.process_frame(f3, hwnd=202, uia_element_count=20, now=11.2))
        # After 2.0s cooldown expires at t=12.5 -> delivers window_switched cleanly!
        p_sw = eng.process_frame(f3, hwnd=202, uia_element_count=20, now=12.5)
        self.assertIsNotNone(p_sw)
        assert p_sw is not None
        self.assertEqual(p_sw.reason, "window_switched")

    def test_move_mouse_and_wait_skip_screenshots_dock_cleanly_and_return_when_idle(self) -> None:
        self.assertNotIn("move_mouse", smartdive_voice.VISUAL_ACTION_TOOLS)
        self.assertNotIn("wait", smartdive_voice.VISUAL_ACTION_TOOLS)
        self.assertIn("move_mouse", smartdive_voice.POINTER_ACTION_TOOLS)

        emitted: list[tuple] = []
        ex = smartdive_voice.ActionExecutor(
            emit_event=lambda ev, payload: emitted.append((ev, payload)),
            screen_size=(1920, 1080),
            move_duration=0.0,
            post_click_hold=0.0,
        )

        sent_responses: list[Any] = []

        class FakeSession:
            async def send_tool_response(self, function_responses):
                sent_responses.extend(function_responses)

        with mock.patch.object(smartdive_voice, "pyautogui") as fake_pg:
            fake_pg.moveTo = mock.Mock()
            resps = asyncio.run(
                ex.handle_tool_calls(
                    FakeSession(),
                    SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(id="m1", name="move_mouse", args={"x": 500, "y": 500}),
                            SimpleNamespace(id="w1", name="wait", args={"seconds": 0.2, "wait_for_settle": False}),
                        ]
                    ),
                )
            )
        self.assertEqual(len(resps), 2)
        for r in resps:
            self.assertEqual(r.scheduling, smartdive_voice.types.FunctionResponseScheduling.WHEN_IDLE)
        self.assertTrue(any(ev == "pointer_dock" for ev, _ in emitted))

    def test_receive_loop_usage_info_deferred_speech_and_max_tool_rounds(self) -> None:
        runner = smartdive_stream.SmartDiveStreamRunner.__new__(smartdive_stream.SmartDiveStreamRunner)
        runner.config = {"max_tool_rounds": 8, "compression_trigger_tokens": 24000}
        runner.assistant_name = "SmartDive"
        runner._shutdown_event = asyncio.Event()
        runner._session_stop_event = asyncio.Event()
        runner._session_wake_event = asyncio.Event()
        runner._model_idle_event = asyncio.Event()
        runner._model_idle_event.set()
        runner._context_sync_queue = asyncio.Queue(maxsize=8)
        runner._rolling_turns = []
        runner._active_viewport_rect = (0, 0, 400, 700)
        runner._last_usage_tokens = 0
        runner._voice_active = True
        runner._voice_mode = "conversation"
        runner._text_session_active = False
        runner._seamless_reconnect = False
        runner.wake_gate = None
        runner.skill_manager = None
        runner.audio_player = smartdive_stream.AudioOutputPlayer()
        runner.uia_worker = SimpleNamespace(get_context_summary=lambda: "")
        runner._wait_for_visual_settle = lambda _s: {"ok": True}

        ipc_events: list[tuple] = []
        runner.ipc = SimpleNamespace(emit=lambda ev, **kw: ipc_events.append((ev, kw)))

        async def _fake_iframe(reason="post_action"):
            return smartdive_stream.VisionPacket(
                kind="iframe", jpeg_bytes=b"\xff\xd8\xff", changed_ratio=1.0, encode_ms=0.5, reason=reason
            )

        runner._capture_fresh_iframe = _fake_iframe

        class FakeExecutor:
            async def handle_tool_calls(self, session, tc):
                return [SimpleNamespace(response={"ok": True})]

        runner.action_executor = FakeExecutor()

        client_turns: list[tuple] = []
        video_frames: list[Any] = []

        # Stream: usage_metadata -> assistant starts speaking -> click tool_call mid-sentence -> turn_complete
        messages = [
            SimpleNamespace(
                usage_metadata=SimpleNamespace(
                    total_token_count=4200,
                    prompt_token_count=3900,
                    response_token_count=300,
                    cached_content_token_count=1000,
                )
            ),
            SimpleNamespace(
                server_content=SimpleNamespace(
                    output_transcription=SimpleNamespace(text="Clicking now", finished=False),
                    turn_complete=False,
                )
            ),
            SimpleNamespace(
                tool_call=SimpleNamespace(
                    function_calls=[SimpleNamespace(id="c1", name="click", args={"x": 500, "y": 500})]
                )
            ),
            SimpleNamespace(server_content=SimpleNamespace(turn_complete=True)),
        ]

        class FakeSession:
            def __init__(self):
                self._yielded = False

            async def receive(self):
                if self._yielded:
                    return
                self._yielded = True
                for m in messages:
                    yield m

            async def send_realtime_input(self, **kwargs):
                video_frames.append(kwargs)

            async def send_client_content(self, **kwargs):
                client_turns.append((runner._model_speaking, kwargs))

        with self.assertLogs("smartdive.stream", level="INFO") as logs:
            asyncio.run(runner._receive_loop(FakeSession(), runner._session_stop_event))

        self.assertTrue(any("LIVE_USAGE total=4200" in ln for ln in logs.output))
        self.assertTrue(any(ev == "token_usage" and kw["total_tokens"] == 4200 for ev, kw in ipc_events))
        # Frame was streamed via realtime_input; client turn was DEFERRED until _model_speaking became False!
        self.assertEqual(len(video_frames), 1)
        self.assertEqual(len(client_turns), 1)
        self.assertFalse(client_turns[0][0])

    def test_resume_ttl_50min_and_stop_phrases_and_typed_stop(self) -> None:
        # Negated stops rejected, conversational stops accepted
        self.assertFalse(smartdive_voice.is_stop_phrase("Hey SmartDive, do not stop"))
        self.assertFalse(smartdive_voice.is_stop_phrase("Hey SmartDive, never stop"))
        self.assertFalse(smartdive_voice.is_stop_phrase("Please stop the video"))
        self.assertTrue(smartdive_voice.is_stop_phrase("okay stop"))
        self.assertTrue(smartdive_voice.is_stop_phrase("stop the game"))
        self.assertTrue(smartdive_voice.is_stop_phrase("ok, stop grinding please"))

        # Resume handle TTL (50 min)
        with tempfile.TemporaryDirectory() as td:
            runner = smartdive_stream.SmartDiveStreamRunner.__new__(smartdive_stream.SmartDiveStreamRunner)
            runner._state_dir = Path(td)
            runner._resume_handle_ttl_s = 3000.0
            runner._resume_handle_saved_at = 0.0
            runner._resume_handle = None
            runner._save_resume_handle("tok-fresh")
            self.assertEqual(runner._get_valid_resume_handle(), "tok-fresh")
            # Age handle past 50 min -> expired!
            runner._resume_handle_saved_at = time.time() - 3300.0
            self.assertIsNone(runner._get_valid_resume_handle())

            # Typed "stop" in _handle_ipc_command aborts active skill_manager!
            aborted: list[str] = []
            runner.assistant_name = "SmartDive"
            runner.audio_player = smartdive_stream.AudioOutputPlayer()
            runner.wake_gate = None
            runner.text_cmd_queue = asyncio.Queue(maxsize=4)
            runner._session_stop_event = asyncio.Event()
            runner._session_wake_event = asyncio.Event()
            runner.ipc = SimpleNamespace(emit=lambda *a, **k: None)
            runner.skill_manager = SimpleNamespace(abort_all=lambda r: aborted.append(r))
            asyncio.run(runner._handle_ipc_command({"cmd": "text_command", "text": "stop the game"}))
            self.assertEqual(aborted, ["stop_phrase"])


if __name__ == "__main__":
    unittest.main()
