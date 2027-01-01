const {
  defaultAssistantName,
  languageCode,
  resolveAssistantName,
} = require("./languages");
const { pointerMode } = require("./input-guard");

// Settings apply one at a time, as soon as someone changes them. Each has its
// own check, so a window can't store anything else.
const flag = (value) => typeof value === "boolean";
const assistantNameValue = (value) =>
  typeof value === "string" &&
  value.trim().length >= 1 &&
  value.trim().length <= 60 &&
  /^[\p{L}\p{N}][\p{L}\p{N} _-]*$/u.test(value.trim());

const options = {
  voice: flag,
  autoListen: flag,
  wake: flag,
  localVoice: flag,
  slow: flag,
  shareControls: flag,
  oneWindow: flag,
  automaticUpdates: flag,
  assistantName: assistantNameValue,
  assistant_name: assistantNameValue,
  reviewMode: (value) => ["matters", "all", "never"].includes(value),
  speed: (value) => ["", "priority", "ultrafast"].includes(value),
  pointerMode: (value) => value === pointerMode(value),
  language: (value) =>
    typeof value === "string" && languageCode(value) === value,
  preferences: (value) => typeof value === "string" && value.length <= 3000,
  show: (value) => ["bar", "dock", "both"].includes(value),
  setupStep: (value) =>
    typeof value === "string" && /^[a-z]{1,20}$/.test(value),
};
function getAssistantName(config) {
  return resolveAssistantName(config);
}
function setOption(config, name, value) {
  if (!Object.hasOwn(options, name) || !options[name](value))
    throw Error("That setting couldn’t be changed.");
  const normalized =
    name === "assistantName" || name === "assistant_name"
      ? value.trim()
      : value;
  const next = { ...config, [name]: normalized };
  // This is their own choice now, so an update leaves it alone.
  if (name === "reviewMode") next.asksLess = true;
  return next;
}
module.exports = { setOption, getAssistantName, defaultAssistantName };
