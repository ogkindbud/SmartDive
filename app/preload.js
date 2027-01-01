const { contextBridge, ipcRenderer: ipc } = require("electron");
contextBridge.exposeInMainWorld("sky", {
  on: (name, fn) => {
    if (["ui", "mark", "clear", "smartdive"].includes(name))
      ipc.on(name, (_, ...args) => fn(...args));
  },
  send: (name, ...args) => {
    if (
      [
        "resize",
        "stop",
        "hide",
        "result",
        "audio",
        "wake",
        "command",
        "next",
        "warm",
        "naming",
        "dockDrag",
        "smartdiveVoiceToggle",
        "smartdiveVoicePause",
        "smartdiveCommand",
        "smartdiveStop",
      ].includes(name)
    )
      ipc.send(name, ...args);
  },
  invoke: (name, ...args) => {
    if (
      [
        "voice",
        "settings",
        "set",
        "connect",
        "models",
        "permissions",
        "testAccess",
        "shortcut",
        "startAtLogin",
        "checkUpdates",
        "openLink",
        "openSetup",
        "smartdiveState",
        "smartdiveSaveApiKey",
      ].includes(name)
    )
      return ipc.invoke(name, ...args);
  },
});
