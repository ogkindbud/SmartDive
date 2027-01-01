const fs = require("node:fs");
const path = require("node:path");
const { spawn } = require("node:child_process");
const { EventEmitter } = require("node:events");

const DEFAULT_CONFIG_PATH = path.join(__dirname, "..", "config.json");
const DEFAULT_ASSISTANT_NAME = "SmartDive";

function loadSmartDiveConfig(configPath = DEFAULT_CONFIG_PATH) {
  const fallback = { assistant_name: DEFAULT_ASSISTANT_NAME };
  try {
    if (!fs.existsSync(configPath)) return fallback;
    const raw = fs.readFileSync(configPath, "utf8");
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return fallback;
    const name =
      typeof parsed.assistant_name === "string" && parsed.assistant_name.trim()
        ? parsed.assistant_name.trim()
        : DEFAULT_ASSISTANT_NAME;
    return { ...parsed, assistant_name: name };
  } catch {
    return fallback;
  }
}

class SmartDiveBridge extends EventEmitter {
  constructor(options = {}) {
    super();
    this.cwd = options.cwd || path.join(__dirname, "..");
    this.configPath = options.configPath || path.join(this.cwd, "config.json");
    this.scriptArg = options.scriptArg || "smartdive_stream.py";
    this.scriptPath =
      options.scriptPath || path.resolve(this.cwd, this.scriptArg);
    this.pythonBin =
      options.pythonBin || process.env.SMARTDIVE_PYTHON || "python";
    const loaded = loadSmartDiveConfig(this.configPath);
    this.assistantName =
      typeof options.assistantName === "string" && options.assistantName.trim()
        ? options.assistantName.trim()
        : loaded.assistant_name;

    this.logFile =
      options.logFile ||
      (typeof loaded.log_file === "string" && loaded.log_file.trim()
        ? path.resolve(this.cwd, loaded.log_file.trim())
        : path.join(this.cwd, "smartdive.log"));
    this.child = null;
    this.running = false;
    this.connected = false;
    this.voiceState = "idle";
    this.voiceMode = "one_shot";
    this.live = false;
    this.driving = false;
    this.audioLevel = 0;
    this.lastStatus = "";
    this.disposed = false;
    this._stdoutBuffer = "";
    this._stderrBuffer = "";
    this._killTimer = null;
  }

  _emitSidecarError(message) {
    const text =
      typeof message === "string" && message.trim()
        ? message.trim()
        : "SmartDive sidecar error.";
    this.lastStatus = text;
    this.emit("sidecarError", { message: text });
    if (this.listenerCount("error") > 0) {
      this.emit("error", new Error(text));
    }
  }

  start() {
    if (this.disposed || this.child) return false;
    if (!fs.existsSync(this.scriptPath)) {
      this.running = false;
      this.connected = false;
      this.live = false;
      this.driving = false;
      this.voiceState = "offline";
      this.lastStatus = "SmartDive sidecar script not found.";
      this.emit("status", { message: this.lastStatus });
      this.emit("voiceState", { state: "offline", live: false });
      return false;
    }

    const args = [this.scriptArg, "--ipc", "--name", this.assistantName];
    let child;
    try {
      child = spawn(this.pythonBin, args, {
        cwd: this.cwd,
        stdio: ["pipe", "pipe", "pipe"],
        windowsHide: true,
      });
    } catch (err) {
      this.running = false;
      this.connected = false;
      this.live = false;
      this.driving = false;
      this.voiceState = "offline";
      const message = `Unable to launch SmartDive sidecar (${err?.code || err?.message || "spawn error"}).`;
      this._emitSidecarError(message);
      this.emit("status", { message });
      this.emit("voiceState", { state: "offline", live: false });
      return false;
    }

    this.child = child;
    this.running = true;
    this.connected = false;
    this._stdoutBuffer = "";
    this._stderrBuffer = "";

    child.stdin?.on("error", () => {
      // Ignore EPIPE / broken pipe when sidecar exits while writing.
    });

    child.stdout?.setEncoding("utf8");
    child.stdout?.on("data", (chunk) => this._handleStdout(chunk));

    child.stderr?.setEncoding("utf8");
    child.stderr?.on("data", (chunk) => this._handleStderr(chunk));

    child.on("error", (err) => {
      if (this.child === child) this.child = null;
      const wasDriving = this.driving;
      this.running = false;
      this.connected = false;
      this.live = false;
      this.driving = false;
      this.audioLevel = 0;
      this.voiceState = "offline";
      if (wasDriving) this.emit("pointerDock", {});
      const message =
        err?.code === "ENOENT"
          ? "Python runtime not found for SmartDive sidecar."
          : `SmartDive sidecar error (${err?.code || err?.message || "unknown"}).`;
      this._emitSidecarError(message);
      this.emit("status", { message });
      this.emit("voiceState", { state: "offline", live: false });
    });

    child.on("exit", (code) => {
      if (this._killTimer) {
        clearTimeout(this._killTimer);
        this._killTimer = null;
      }
      if (this.child === child) this.child = null;
      const wasDriving = this.driving;
      this.running = false;
      this.connected = false;
      this.live = false;
      this.driving = false;
      this.audioLevel = 0;
      this.voiceState = "offline";
      if (wasDriving) this.emit("pointerDock", {});
      if (!this.disposed) {
        this.emit("voiceState", { state: "offline", live: false });
        const message = code
          ? `SmartDive sidecar offline (exit ${code}).`
          : "SmartDive sidecar offline.";
        this.lastStatus = message;
        this.emit("status", { message });
      }
    });

    return true;
  }

  _handleStdout(chunk) {
    this._stdoutBuffer += String(chunk);
    const lines = this._stdoutBuffer.split(/\r?\n/);
    this._stdoutBuffer = lines.pop() ?? "";
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) continue;
      let msg;
      try {
        msg = JSON.parse(line);
      } catch {
        // Ignore non-JSON log lines safely.
        continue;
      }
      this._handleMessage(msg);
    }
  }

  _appendBridgeLog(line) {
    if (!this.logFile || !line) return;
    if (/x-goog-api-key|AIza[0-9A-Za-z_-]{20,}/i.test(line)) return;
    try {
      const stamp = new Date().toISOString();
      fs.appendFileSync(this.logFile, `${stamp} [BRIDGE] ${line}\n`, "utf8");
    } catch {
      // Ignore file-logging errors cleanly.
    }
  }

  _handleStderr(chunk) {
    this._stderrBuffer += String(chunk);
    const lines = this._stderrBuffer.split(/\r?\n/);
    this._stderrBuffer = lines.pop() ?? "";
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) continue;
      if (/GEMINI_API_KEY/i.test(line)) {
        const message = "GEMINI_API_KEY is missing for SmartDive voice.";
        this.lastStatus = message;
        this.emit("status", { message });
      } else if (/Traceback|Error:|Exception:/i.test(line)) {
        this._appendBridgeLog(`STDERR: ${line}`);
      }
    }
  }

  _handleMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    const kind = msg.event || msg.type;
    if (typeof kind !== "string") return;

    switch (kind) {
      case "ready": {
        this.connected = true;
        if (this.voiceState === "offline") this.voiceState = "idle";
        const rawName = msg.assistant_name || msg.name;
        if (typeof rawName === "string" && rawName.trim()) {
          this.assistantName = rawName.trim();
        }
        const message =
          typeof msg.message === "string" && msg.message.trim()
            ? msg.message.trim()
            : `${this.assistantName} ready`;
        this.lastStatus = message;
        this.emit("ready", { assistantName: this.assistantName, message });
        this.emit("status", { message });
        break;
      }
      case "pong": {
        this.emit("pong", { id: msg.id, ts: msg.ts });
        break;
      }
      case "voice_state": {
        const state =
          typeof msg.state === "string" && msg.state.trim()
            ? msg.state.trim()
            : msg.live
              ? "listening"
              : "standby";
        const live =
          typeof msg.live === "boolean"
            ? msg.live
            : state === "listening" || state === "speaking" || state === "live";
        if (typeof msg.mode === "string" && msg.mode.trim()) {
          this.voiceMode =
            msg.mode.trim().toLowerCase() === "conversation"
              ? "conversation"
              : "one_shot";
        }
        this.voiceState = state;
        this.live = live;
        if (!live) this.audioLevel = 0;
        this.emit("voiceState", { state, live, mode: this.voiceMode });
        break;
      }
      case "audio_level": {
        const raw = Number(msg.level);
        const level = Number.isFinite(raw) ? Math.max(0, Math.min(1, raw)) : 0;
        this.audioLevel = level;
        this.emit("audioLevel", { level });
        break;
      }
      case "pointer_move": {
        const x = Number(msg.x);
        const y = Number(msg.y);
        if (!Number.isFinite(x) || !Number.isFinite(y)) return;
        this.driving = true;
        this.emit("pointerMove", {
          x,
          y,
          normalized: Boolean(msg.normalized),
          slow: Boolean(msg.slow),
        });
        break;
      }
      case "pointer_click": {
        const x =
          msg.x !== undefined && Number.isFinite(Number(msg.x))
            ? Number(msg.x)
            : undefined;
        const y =
          msg.y !== undefined && Number.isFinite(Number(msg.y))
            ? Number(msg.y)
            : undefined;
        this.driving = true;
        this.emit("pointerClick", {
          x,
          y,
          normalized: Boolean(msg.normalized),
          button: typeof msg.button === "string" ? msg.button : "left",
        });
        break;
      }
      case "pointer_dock": {
        this.driving = false;
        this.emit("pointerDock", {});
        break;
      }
      case "transcript": {
        const text = typeof msg.text === "string" ? msg.text : "";
        const role = typeof msg.role === "string" ? msg.role : "assistant";
        if (text) this.emit("transcript", { text, role });
        break;
      }
      case "status": {
        const message = typeof msg.message === "string" ? msg.message : "";
        this.lastStatus = message;
        this.emit("status", { message });
        break;
      }
      case "error": {
        const message =
          typeof msg.message === "string" && msg.message.trim()
            ? msg.message.trim()
            : "SmartDive sidecar error.";
        this._emitSidecarError(message);
        break;
      }
      default:
        break;
    }
  }

  _writeCommand(payload) {
    const stdin = this.child?.stdin;
    if (!stdin || stdin.destroyed || !stdin.writable) return false;
    try {
      stdin.write(JSON.stringify(payload) + "\n");
      return true;
    } catch {
      return false;
    }
  }

  startVoice(mode = "one_shot") {
    const normalized =
      typeof mode === "string" && mode.trim().toLowerCase() === "conversation"
        ? "conversation"
        : "one_shot";
    this.voiceMode = normalized;
    if (
      this._writeCommand({
        cmd: "start_voice",
        bypass_wake: true,
        mode: normalized,
      })
    )
      return true;
    this.live = true;
    this.voiceState = "listening";
    this.emit("voiceState", {
      state: this.voiceState,
      live: true,
      mode: this.voiceMode,
    });
    return false;
  }

  stopVoice() {
    if (this._writeCommand({ cmd: "stop_voice" })) return true;
    this.live = false;
    this.audioLevel = 0;
    this.voiceState = this.running ? "standby" : "offline";
    this.emit("voiceState", {
      state: this.voiceState,
      live: false,
      mode: this.voiceMode,
    });
    return false;
  }

  toggleVoice(mode) {
    const payload = { cmd: "toggle_voice" };
    if (typeof mode === "string" && mode.trim()) {
      const normalized =
        mode.trim().toLowerCase() === "conversation"
          ? "conversation"
          : "one_shot";
      this.voiceMode = normalized;
      payload.mode = normalized;
    }
    if (this._writeCommand(payload)) return true;
    this.live = !this.live;
    this.voiceState = this.live ? "listening" : "standby";
    if (!this.live) this.audioLevel = 0;
    this.emit("voiceState", {
      state: this.voiceState,
      live: this.live,
      mode: this.voiceMode,
    });
    return false;
  }

  pauseVoice() {
    if (this._writeCommand({ cmd: "pause_voice" })) return true;
    this.live = false;
    this.audioLevel = 0;
    this.voiceState = "paused";
    this.emit("voiceState", { state: this.voiceState, live: false });
    return false;
  }

  sendCommand(text) {
    if (typeof text !== "string" || !text.trim()) return false;
    return this._writeCommand({ cmd: "text_command", text: text.trim() });
  }

  emergencyStop() {
    const sent = this._writeCommand({ cmd: "stop" });
    const wasDriving = this.driving;
    this.live = false;
    this.driving = false;
    this.audioLevel = 0;
    this.voiceState = this.running ? "idle" : "offline";
    if (wasDriving) this.emit("pointerDock", {});
    this.emit("voiceState", { state: this.voiceState, live: false });
    return sent;
  }

  setAssistantName(name) {
    if (typeof name !== "string" || !name.trim()) return false;
    this.assistantName = name.trim();
    return this._writeCommand({ cmd: "set_name", name: this.assistantName });
  }

  reloadKey() {
    return this._writeCommand({ cmd: "reload_key" });
  }

  getState() {
    return {
      running: this.running,
      connected: this.connected,
      assistantName: this.assistantName,
      voiceState: this.voiceState,
      voiceMode: this.voiceMode,
      live: this.live,
      driving: this.driving,
      audioLevel: this.audioLevel,
      status: this.lastStatus,
    };
  }

  stop() {
    const child = this.child;
    this.child = null;
    this.running = false;
    this.connected = false;
    this.live = false;
    this.driving = false;
    this.audioLevel = 0;
    this.voiceState = "offline";

    if (!child) return;
    try {
      if (child.stdin && !child.stdin.destroyed && child.stdin.writable) {
        child.stdin.write(JSON.stringify({ cmd: "stop" }) + "\n");
        child.stdin.write(JSON.stringify({ cmd: "shutdown" }) + "\n");
        child.stdin.end();
      }
    } catch {
      // Ignore write/end errors during shutdown.
    }
    try {
      child.kill();
    } catch {
      // Ignore if process already exited.
    }
    if (this._killTimer) clearTimeout(this._killTimer);
    this._killTimer = setTimeout(() => {
      try {
        if (!child.killed) child.kill("SIGKILL");
      } catch {
        // Ignore if already dead.
      }
      this._killTimer = null;
    }, 1500);
    this._killTimer.unref?.();
  }

  dispose() {
    this.disposed = true;
    this.stop();
    this.removeAllListeners();
  }
}

module.exports = { SmartDiveBridge, loadSmartDiveConfig };
