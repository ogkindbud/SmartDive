const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { EventEmitter } = require("node:events");
const { PassThrough } = require("node:stream");
const {
  SmartDiveBridge,
  loadSmartDiveConfig,
} = require("../app/smartdive-bridge");

function createStubChild() {
  const child = new EventEmitter();
  child.stdin = new PassThrough();
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  child.killed = false;
  child.written = [];
  child.stdin.on("data", (chunk) => {
    for (const line of String(chunk).split(/\r?\n/)) {
      const trimmed = line.trim();
      if (trimmed) child.written.push(JSON.parse(trimmed));
    }
  });
  child.kill = (sig) => {
    child.killed = true;
    child.killSignal = sig || "SIGTERM";
    return true;
  };
  return child;
}

function attachStubChild(bridge, child) {
  bridge.child = child;
  bridge.running = true;
  bridge.connected = false;
  child.stdout.setEncoding("utf8");
  child.stdout.on("data", (chunk) => bridge._handleStdout(chunk));
  child.stderr.setEncoding("utf8");
  child.stderr.on("data", (chunk) => bridge._handleStderr(chunk));
}

test("loadSmartDiveConfig reads repo config.json and defaults safely", (t) => {
  const cfg = loadSmartDiveConfig();
  assert.equal(cfg.assistant_name, "SmartDive");

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "smartdive-cfg-"));
  t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

  const customPath = path.join(tmpDir, "custom.json");
  fs.writeFileSync(
    customPath,
    JSON.stringify({ assistant_name: "  Nova  ", sample_rate: 16000 }),
    "utf8",
  );
  const custom = loadSmartDiveConfig(customPath);
  assert.equal(custom.assistant_name, "Nova");
  assert.equal(custom.sample_rate, 16000);

  const missing = loadSmartDiveConfig(path.join(tmpDir, "missing.json"));
  assert.equal(missing.assistant_name, "SmartDive");

  const invalidPath = path.join(tmpDir, "bad.json");
  fs.writeFileSync(invalidPath, "{not-valid-json", "utf8");
  assert.equal(loadSmartDiveConfig(invalidPath).assistant_name, "SmartDive");
});

test("SmartDiveBridge parses NDJSON sidecar events, clamps audio, tracks pointer & voice, and sends canonical commands", () => {
  const bridge = new SmartDiveBridge();
  const child = createStubChild();
  attachStubChild(bridge, child);

  const events = {
    ready: [],
    pong: [],
    voiceState: [],
    audioLevel: [],
    pointerMove: [],
    pointerClick: [],
    pointerDock: [],
    transcript: [],
    status: [],
  };
  for (const name of Object.keys(events)) {
    bridge.on(name, (payload) => events[name].push(payload));
  }

  // ready event syncs custom assistant_name (even across split chunks)
  const readyLine =
    JSON.stringify({
      type: "ready",
      assistant_name: "SmartDive Prime",
      model: "gemini-live-1",
    }) + "\n";
  child.stdout.write(readyLine.slice(0, 18));
  child.stdout.write(readyLine.slice(18));
  assert.equal(bridge.connected, true);
  assert.equal(bridge.assistantName, "SmartDive Prime");
  assert.equal(events.ready.length, 1);
  assert.equal(events.ready[0].assistantName, "SmartDive Prime");

  // pong event
  child.stdout.write(JSON.stringify({ type: "pong", id: 42, ts: 1234.5 }) + "\n");
  assert.deepEqual(events.pong, [{ id: 42, ts: 1234.5 }]);

  // voice_state transitions: live -> standby -> listening -> idle
  child.stdout.write(JSON.stringify({ type: "voice_state", state: "live" }) + "\n");
  assert.equal(bridge.live, true);
  assert.equal(bridge.voiceState, "live");

  // audio_level clamping to [0, 1]
  child.stdout.write(JSON.stringify({ type: "audio_level", level: -0.4 }) + "\n");
  child.stdout.write(JSON.stringify({ type: "audio_level", level: 0.65 }) + "\n");
  child.stdout.write(JSON.stringify({ type: "audio_level", level: 3.7 }) + "\n");
  child.stdout.write(JSON.stringify({ type: "audio_level", level: "bad" }) + "\n");
  assert.deepEqual(
    events.audioLevel.map((e) => e.level),
    [0, 0.65, 1, 0],
  );

  // Set non-zero audio level, then verify standby resets live & audioLevel
  child.stdout.write(JSON.stringify({ type: "audio_level", level: 0.5 }) + "\n");
  assert.equal(bridge.audioLevel, 0.5);
  child.stdout.write(
    JSON.stringify({ type: "voice_state", state: "standby" }) + "\n",
  );
  assert.equal(bridge.live, false);
  assert.equal(bridge.voiceState, "standby");
  assert.equal(bridge.audioLevel, 0);
  assert.deepEqual(events.voiceState.at(-1), {
    state: "standby",
    live: false,
    mode: "one_shot",
  });

  // pointer_move -> driving=true, pointer_click, pointer_dock -> driving=false
  child.stdout.write(
    JSON.stringify({
      type: "pointer_move",
      x: 420,
      y: 260,
      normalized: false,
      slow: true,
    }) + "\n",
  );
  assert.equal(bridge.driving, true);
  assert.deepEqual(events.pointerMove, [
    { x: 420, y: 260, normalized: false, slow: true },
  ]);

  child.stdout.write(
    JSON.stringify({
      type: "pointer_click",
      x: 420,
      y: 260,
      button: "left",
    }) + "\n",
  );
  assert.equal(bridge.driving, true);
  assert.deepEqual(events.pointerClick, [
    { x: 420, y: 260, normalized: false, button: "left" },
  ]);

  child.stdout.write(
    JSON.stringify({ type: "pointer_dock", reason: "action_complete" }) + "\n",
  );
  assert.equal(bridge.driving, false);
  assert.equal(events.pointerDock.length, 1);

  // Outbound commands: startVoice, stopVoice, toggleVoice, pauseVoice, sendCommand
  assert.equal(bridge.startVoice("conversation"), true);
  assert.equal(bridge.stopVoice(), true);
  assert.equal(bridge.toggleVoice(), true);
  assert.equal(bridge.pauseVoice(), true);
  assert.equal(bridge.sendCommand("  open calculator  "), true);
  assert.equal(bridge.sendCommand("   "), false);

  assert.deepEqual(child.written, [
    { cmd: "start_voice", bypass_wake: true, mode: "conversation" },
    { cmd: "stop_voice" },
    { cmd: "toggle_voice" },
    { cmd: "pause_voice" },
    { cmd: "text_command", text: "open calculator" },
  ]);

  // Move pointer and activate voice again, then emergencyStop docks pointer & clears live
  child.stdout.write(
    JSON.stringify({ type: "voice_state", state: "listening" }) + "\n",
  );
  child.stdout.write(JSON.stringify({ type: "audio_level", level: 0.8 }) + "\n");
  child.stdout.write(
    JSON.stringify({ type: "pointer_move", x: 100, y: 200 }) + "\n",
  );
  assert.equal(bridge.live, true);
  assert.equal(bridge.driving, true);

  const docksBefore = events.pointerDock.length;
  assert.equal(bridge.emergencyStop(), true);
  assert.equal(bridge.live, false);
  assert.equal(bridge.driving, false);
  assert.equal(bridge.audioLevel, 0);
  assert.equal(events.pointerDock.length, docksBefore + 1);
  assert.deepEqual(child.written.at(-1), { cmd: "stop" });
  assert.deepEqual(events.voiceState.at(-1), { state: "idle", live: false });

  // dispose() sends stop + shutdown, kills child, and removes listeners
  bridge.dispose();
  assert.equal(bridge.disposed, true);
  assert.equal(bridge.running, false);
  assert.equal(bridge.child, null);
  assert.equal(child.killed, true);
  assert.deepEqual(child.written.slice(-2), [
    { cmd: "stop" },
    { cmd: "shutdown" },
  ]);
  assert.equal(bridge.listenerCount("voiceState"), 0);
  assert.equal(bridge.listenerCount("pointerDock"), 0);
});

test("SmartDiveBridge offline voice controls update optimistic state cleanly", () => {
  const bridge = new SmartDiveBridge();
  const states = [];
  bridge.on("voiceState", (s) => states.push(s));

  assert.equal(bridge.toggleVoice(), false);
  assert.equal(bridge.live, true);
  assert.equal(bridge.voiceState, "listening");

  assert.equal(bridge.toggleVoice(), false);
  assert.equal(bridge.live, false);
  assert.equal(bridge.voiceState, "standby");

  assert.equal(bridge.startVoice(), false);
  assert.equal(bridge.live, true);

  assert.equal(bridge.pauseVoice(), false);
  assert.equal(bridge.live, false);
  assert.equal(bridge.voiceState, "paused");

  assert.equal(bridge.stopVoice(), false);
  assert.equal(bridge.live, false);
  assert.equal(bridge.voiceState, "offline");

  assert.equal(states.length, 5);
  bridge.dispose();
});

test("SmartDiveBridge spawns a real Node JSON-line mock sidecar and tears down cleanly", async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "smartdive-ipc-"));
  let childProc = null;
  t.after(async () => {
    bridge.dispose();
    if (childProc && childProc.exitCode === null && childProc.signalCode === null) {
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, 1000);
        childProc.once("exit", () => {
          clearTimeout(timer);
          resolve();
        });
      });
    }
    fs.rmSync(tmpDir, {
      recursive: true,
      force: true,
      maxRetries: 5,
      retryDelay: 50,
    });
  });

  fs.writeFileSync(
    path.join(tmpDir, "package.json"),
    JSON.stringify({ type: "commonjs" }),
    "utf8",
  );
  const mockScript = path.join(tmpDir, "mock_sidecar.cjs");
  fs.writeFileSync(
    mockScript,
    `
const readline = require("node:readline");
const nameIdx = process.argv.indexOf("--name");
const assistantName = nameIdx >= 0 ? process.argv[nameIdx + 1] : "SmartDive";
const emit = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n");
emit({ type: "ready", assistant_name: assistantName });

const rl = readline.createInterface({ input: process.stdin });
rl.on("line", (line) => {
  if (!line.trim()) return;
  const cmd = JSON.parse(line);
  if (cmd.cmd === "start_voice") {
    emit({ type: "voice_state", state: "listening" });
    emit({ type: "audio_level", level: 0.42 });
  } else if (cmd.cmd === "text_command") {
    emit({ type: "pointer_move", x: 320, y: 180 });
    emit({ type: "pointer_click", x: 320, y: 180, button: "left" });
    emit({ type: "transcript", role: "user", text: cmd.text });
  } else if (cmd.cmd === "stop") {
    emit({ type: "voice_state", state: "idle" });
    emit({ type: "pointer_dock", reason: "stop" });
  } else if (cmd.cmd === "shutdown") {
    process.exit(0);
  }
});
`,
    "utf8",
  );

  const bridge = new SmartDiveBridge({
    cwd: tmpDir,
    pythonBin: process.execPath,
    scriptArg: "mock_sidecar.cjs",
    assistantName: "SmartDive",
  });
  const waitForEvent = (eventName) =>
    new Promise((resolve, reject) => {
      const timer = setTimeout(
        () => reject(new Error(`Timed out waiting for ${eventName}`)),
        4000,
      );
      bridge.once(eventName, (payload) => {
        clearTimeout(timer);
        resolve(payload);
      });
    });

  const readyP = waitForEvent("ready");
  assert.equal(bridge.start(), true);
  childProc = bridge.child;
  const ready = await readyP;
  assert.equal(ready.assistantName, "SmartDive");

  const voiceP = waitForEvent("voiceState");
  const levelP = waitForEvent("audioLevel");
  assert.equal(bridge.startVoice("conversation"), true);
  assert.deepEqual(await voiceP, {
    state: "listening",
    live: true,
    mode: "conversation",
  });
  assert.deepEqual(await levelP, { level: 0.42 });

  const moveP = waitForEvent("pointerMove");
  const clickP = waitForEvent("pointerClick");
  const transcriptP = waitForEvent("transcript");
  assert.equal(bridge.sendCommand("click search"), true);
  assert.deepEqual(await moveP, {
    x: 320,
    y: 180,
    normalized: false,
    slow: false,
  });
  assert.deepEqual(await clickP, {
    x: 320,
    y: 180,
    normalized: false,
    button: "left",
  });
  assert.deepEqual(await transcriptP, { role: "user", text: "click search" });
  assert.equal(bridge.getState().driving, true);

  const dockP = waitForEvent("pointerDock");
  assert.equal(bridge.emergencyStop(), true);
  await dockP;
  assert.equal(bridge.getState().driving, false);
  assert.equal(bridge.getState().live, false);

  bridge.dispose();
  assert.equal(bridge.running, false);
});

test("SmartDiveBridge parses skill_state, skill_progress, skill_escalation, and token_usage and tracks skillActive for Esc", () => {
  const bridge = new SmartDiveBridge();
  const child = createStubChild();
  attachStubChild(bridge, child);

  const skillStates = [];
  const skillProgress = [];
  const escalations = [];
  const tokenUsages = [];
  const statuses = [];
  bridge.on("skillState", (e) => skillStates.push(e));
  bridge.on("skillProgress", (e) => skillProgress.push(e));
  bridge.on("skillEscalation", (e) => escalations.push(e));
  bridge.on("tokenUsage", (e) => tokenUsages.push(e));
  bridge.on("status", (e) => statuses.push(e));

  child.stdout.write(
    JSON.stringify({
      type: "skill_state",
      state: "running",
      skill_id: "wwe-champions",
      character: "Seth Rollins",
      cycles: 2,
      max_cycles: 50,
    }) + "\n",
  );
  assert.equal(bridge.getState().skillActive, true);
  assert.equal(bridge.getState().skillState, "running");
  assert.equal(skillStates.at(-1).character, "Seth Rollins");

  child.stdout.write(
    JSON.stringify({
      type: "skill_progress",
      skill_id: "wwe-champions",
      character: "Seth Rollins",
      cycles: 3,
      max_cycles: 50,
      last_action: "match3:Kx4",
    }) + "\n",
  );
  assert.equal(skillProgress.length, 1);
  assert.match(statuses.at(-1).message, /Seth Rollins/);

  child.stdout.write(
    JSON.stringify({
      type: "skill_escalation",
      skill_id: "wwe-champions",
      kind: "guard",
      reason: "Verification prompt detected — please complete manually",
    }) + "\n",
  );
  assert.equal(escalations.length, 1);
  assert.equal(escalations[0].kind, "guard");
  assert.match(statuses.at(-1).message, /Action needed \(guard\)/);

  child.stdout.write(
    JSON.stringify({
      type: "token_usage",
      total_tokens: 4200,
      prompt_tokens: 3900,
      response_tokens: 300,
      cached_tokens: 1000,
      trigger_tokens: 24000,
    }) + "\n",
  );
  assert.deepEqual(tokenUsages, [
    {
      totalTokens: 4200,
      promptTokens: 3900,
      responseTokens: 300,
      cachedTokens: 1000,
      triggerTokens: 24000,
    },
  ]);

  assert.equal(bridge.emergencyStop(), true);
  assert.equal(bridge.getState().skillActive, false);
});
