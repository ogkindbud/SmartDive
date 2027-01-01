#!/usr/bin/env python3
"""Non-blocking StudioUI telemetry helper for SmartDive swarm agents."""
import argparse
import json
import sys
import urllib.request
from datetime import datetime, timezone

DISPLAY_NAMES = {
    "neon": "NEON (Boss)",
    "manager-1": "Manager 1 · Backend",
    "subagent-1a": "1A · Delta Vision",
    "subagent-1b": "1B · Voice & Action",
    "manager-2": "Manager 2 · Frontend",
    "subagent-2a": "2A · Universe Dock",
    "subagent-2b": "2B · Overlay & IPC",
}


def emit(
    agent_id: str,
    role: str,
    status: str,
    current_task: str,
    progress_pct: int,
    url: str = "http://127.0.0.1:3333/api/status",
    project_name: str = "SmartDive",
) -> bool:
    state = status.lower()
    if state in ("working", "running", "active", "in_progress"):
        state = "executing"
    elif state in ("done", "complete", "completed"):
        state = "idle"
    elif state not in ("executing", "thinking", "searching", "waiting", "idle"):
        state = "executing"

    aid = agent_id.lower()
    name = DISPLAY_NAMES.get(aid, agent_id)
    label = f"[{aid.upper()} {progress_pct}%] {current_task}"
    payload = {
        "project_name": project_name,
        "subtitle": "Parallel Swarm Build",
        "agent": aid,
        "agent_id": aid,
        "name": name,
        "role": role,
        "state": state,
        "status": state,
        "task": label,
        "current_task": current_task,
        "progress_pct": progress_pct,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return 200 <= resp.status < 300
    except Exception as exc:
        print(f"[StudioUI offline/unreachable] {label} ({exc})", file=sys.stderr)
        return False


def main():
    p = argparse.ArgumentParser(description="Emit telemetry to StudioUI")
    p.add_argument("--agent-id", required=True)
    p.add_argument("--role", required=True)
    p.add_argument("--status", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--progress", type=int, default=0)
    p.add_argument("--url", default="http://127.0.0.1:3333/api/status")
    p.add_argument("--project-name", default="SmartDive")
    args = p.parse_args()
    ok = emit(
        args.agent_id,
        args.role,
        args.status,
        args.task,
        args.progress,
        args.url,
        args.project_name,
    )
    print(json.dumps({"ok": ok, "agent_id": args.agent_id, "progress_pct": args.progress}))


if __name__ == "__main__":
    main()
