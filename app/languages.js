const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const phrases = require("./phrases.json");

const DEFAULT_ASSISTANT_NAME = "SmartDive";
const CONFIG_PATH = join(__dirname, "..", "config.json");

function defaultAssistantName() {
  try {
    const raw = JSON.parse(readFileSync(CONFIG_PATH, "utf8"));
    if (
      raw &&
      typeof raw.assistant_name === "string" &&
      raw.assistant_name.trim()
    )
      return raw.assistant_name.trim();
  } catch {
    // Fall back to default when config.json is absent or unreadable.
  }
  return DEFAULT_ASSISTANT_NAME;
}

function resolveAssistantName(assistantName) {
  if (typeof assistantName === "string" && assistantName.trim())
    return assistantName.trim();
  if (assistantName && typeof assistantName === "object") {
    const fromOption =
      assistantName.assistantName ?? assistantName.assistant_name;
    if (typeof fromOption === "string" && fromOption.trim())
      return fromOption.trim();
  }
  return defaultAssistantName();
}

function assistantNameTokens(assistantName) {
  const name = resolveAssistantName(assistantName);
  const spaced = name
    .replace(/[-_\s]+/g, " ")
    .replace(/([\p{Ll}\p{N}])(\p{Lu})/gu, "$1 $2")
    .replace(/(\p{Lu}+)(\p{Lu}\p{Ll})/gu, "$1 $2");
  const tokens = spaced.split(/\s+/).filter(Boolean);
  return tokens.length ? tokens : [DEFAULT_ASSISTANT_NAME];
}

function escapeRegex(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function assistantNamePattern(assistantName) {
  return assistantNameTokens(assistantName).map(escapeRegex).join("[\\s\\-_]*");
}

function editDistance(a, b) {
  const m = a.length;
  const n = b.length;
  const row = Array.from({ length: n + 1 }, (_, j) => j);
  for (let i = 1; i <= m; i++) {
    let prev = i - 1;
    row[0] = i;
    for (let j = 1; j <= n; j++) {
      const temp = row[j];
      row[j] =
        a[i - 1] === b[j - 1] ? prev : 1 + Math.min(prev, row[j], row[j - 1]);
      prev = temp;
    }
  }
  return row[n];
}

// The picker and the prompt use the same closed list. Never interpolate a raw
// setting as an instruction, or send an arbitrary locale to whisper-server.
const whisperCodes = new Set(
  `af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fr gl
   gu ha haw he hi hr ht hu hy id is it ja jw ka kk km kn ko la lb ln lo lt lv
   mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si sk sl
   sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh fo`.split(
    /\s+/,
  ),
);

// These languages can be used with capable text and native audio models even
// when the bundled Whisper vocabulary has no corresponding language token.
const otherCodes = `ab ace ak ast awa az-Arab bal ban bem bho bm brx ckb co cv
 doi dyo dv dz ee eo ff fil fon fy ga gd gom gsw hil hmn ig ilo jv kab kam kg
 ki kok kr ks ku ky lg lu lua luo mai mni mos nd nds new nso ny om or os pcm
 raj rn rw sat sc scn se sg ss st syr ti tn ts ug ve wal wo xh yue za zgh zu
 zh-Hans zh-Hant pt-BR pt-PT sr-Latn pa-Arab nb`.split(/\s+/);

const writingSystems = {
  "zh-Hans": "Simplified Chinese",
  "zh-Hant": "Traditional Chinese",
  "sr-Latn": "Serbian (Latin)",
  "pa-Arab": "Punjabi (Shahmukhi)",
  "az-Arab": "Azerbaijani (Arabic script)",
};
const aliases = { fil: "tl", jv: "jw", nb: "no" };
const supported = new Set([...whisperCodes, ...otherCodes]);
for (const code of ["tl", "jw", "no"]) supported.delete(code);
const english = new Intl.DisplayNames("en", {
  type: "language",
  fallback: "none",
});
const name = (code) => writingSystems[code] || english.of(code) || code;
function languageCode(value) {
  return supported.has(value) ? value : "auto";
}
function whisperLanguage(value) {
  const id = languageCode(value);
  if (id === "auto") return "auto";
  const base = id.split("-")[0];
  const token = aliases[base] || base;
  return whisperCodes.has(token) ? token : null;
}
function languageInstructions(value) {
  const id = languageCode(value);
  const rule =
    id === "auto"
      ? "Reply in the language of the latest spoken or typed request, regardless of the screen language."
      : "Expect spoken and typed requests in " +
        name(id) +
        " and reply in " +
        name(id) +
        ".";
  return (
    rule +
    " Honor explicit language requests. Preserve literal text, names and UI labels. Keep tool names, parameters, app IDs and shortcut keys unchanged."
  );
}
// Resolve UI wording only for scripts in the bundled phrasebook.
function phraseId(id) {
  if (Object.hasOwn(phrases, id)) return id;
  if (id === "zh-Hans") return "zh";
  if (id === "pt-PT") return "pt";
}
// Whisper uses zh for both scripts. Share only the exact shortcuts and
// keep the selected script for examples, status text and model replies.
function shortcutLanguage(id) {
  return id === "zh-Hant" ? "zh" : phraseId(id);
}
function withoutTrailingPunctuation(text) {
  return text.replace(/[。.!！?？؟۔।።]+$/u, "");
}
// Workflows also accept these prefixes but their values are case-sensitive.
// Whisper can write the greeting as a sentence, such as “Hey SmartDive. Scroll down.”
function withoutCommandPrefix(input, assistantName) {
  const pattern = assistantNamePattern(assistantName);
  const wakePrefix = new RegExp(
    `^(?:hey,?\\s+)?(?:${pattern})[,.:;!?]?\\s+`,
    "iu",
  );
  return input
    .replace(wakePrefix, "")
    .replace(/^(?:please,?\s+)?(?:can|could)\s+you\s+/i, "")
    .replace(/^please,?\s+/i, "");
}
// What followed “Hey <assistant_name>” or “<assistant_name>”, or undefined if
// it didn't start with that. Case-insensitive, punctuation-tolerant, and
// CamelCase-aware (e.g. SmartDive matches both SmartDive and Smart Dive).
function afterName(text, assistantName) {
  if (typeof text !== "string" || !text.trim()) return undefined;
  const pattern = assistantNamePattern(assistantName);
  const nameHeard = new RegExp(
    `^[^\\p{L}\\p{N}]*(?:(?:t?hey|hay|hi|he|here|k|key|ok(?:ay)?|pay|say|stay|take)[^\\p{L}\\p{N}]+)?(?:${pattern})(?![\\p{L}\\p{N}])`,
    "iu",
  );
  const name = text.match(nameHeard)?.[0];
  if (name) return text.slice(name.length).replace(/^[\s\p{P}]+/u, "");
}
// Close enough to the assistant name for a second look in a noisy room. A label
// for a sound, such as “(water splashing)”, isn't.
function almostName(text, assistantName) {
  if (typeof text !== "string") return false;
  const trimmed = text.trim();
  if (!trimmed || /^[^\p{L}\p{N}]*[([]/u.test(trimmed)) return false;
  const tokens = assistantNameTokens(assistantName);
  const target = tokens.join("").toLowerCase();
  if (!target) return false;
  const withoutGreeting = trimmed.replace(
    /^[^\p{L}\p{N}]*(?:t?hey|hay|hi|he|hail|here|ok(?:ay)?|pay|say|stay|take)[^\p{L}\p{N}]+/iu,
    "",
  );
  const words = (withoutGreeting.match(/[\p{L}\p{N}]+/gu) ?? []).map((w) =>
    w.toLowerCase(),
  );
  if (!words.length) return false;
  const maxSpan = Math.min(words.length, Math.max(tokens.length, 2));
  for (let span = 1; span <= maxSpan; span++) {
    const candidate = words.slice(0, span).join("");
    const maxLen = Math.max(candidate.length, target.length);
    if (!maxLen) continue;
    if (1 - editDistance(candidate, target) / maxLen >= 0.65) return true;
  }
  return false;
}
// It only says who is meant.
function onlyName(text, assistantName) {
  if (typeof text !== "string" || !text.trim()) return false;
  const pattern = assistantNamePattern(assistantName);
  const exact = new RegExp(
    `^[^\\p{L}\\p{N}]*(?:(?:hey|hi|ok(?:ay)?)[^\\p{L}\\p{N}]+)?(?:${pattern})[^\\p{L}\\p{N}]*$`,
    "iu",
  );
  return exact.test(text);
}
function spoken(input, assistantName) {
  const text = withoutTrailingPunctuation(input.trim().toLowerCase())
    .trim()
    .replace(/\s+/g, " ");
  return withoutCommandPrefix(text, assistantName).replace(/,? please$/, "");
}
// Spanish puts a mark at both ends of an exclamation.
function sentence(text) {
  return withoutTrailingPunctuation(text.replace(/\s+/gu, " ").trimEnd())
    .replace(/^\s*¡/u, "")
    .trim();
}
function normalize(text) {
  return sentence(
    text
      .normalize("NFC")
      .toLowerCase()
      .replaceAll("’", "'")
      .replace(/[\u064B-\u0652\u0640]/gu, ""),
  );
}
// Match only the whole command, in any language, whichever one is selected. Keep
// every character inside the words. The phrasebook leaves out words that also
// mean “close it”, such as “বন্ধ করো”.
const stopText = (text) =>
  sentence(text.normalize("NFC").toLowerCase().replaceAll("’", "'"));
const stops = new Set(
  Object.values(phrases).flatMap(({ stop }) => [stop].flat().map(stopText)),
);
// Somebody in a hurry says it more than once.
const once = (text) => text.replace(/^(\p{L}.*?)(?:[\s\p{P}]*\1)+$/u, "$1");
const spokenStop = (text, assistantName) =>
  stops.has(once(stopText(spoken(text, assistantName))));
// “Stop” ends the work first. “Stop listening” always ends listening too.
const stopsListening = (text, assistantName) =>
  spokenStop(text, assistantName) && /listening|듣기|聆[听聽]/iu.test(text);
// Opens the assistant's own settings, not the computer's.
function settingsCommand(text, assistantName) {
  const pattern = assistantNamePattern(assistantName);
  const cleaned = withoutTrailingPunctuation(
    text.normalize("NFKC").toLowerCase().replace(/[’',]/g, ""),
  ).trim();
  const dynamic = new RegExp(
    `^(?:hey )?(?:open |show )?(?:${pattern})s? settings?$` +
      `|^(?:open|show(?: me)?|change) your settings$` +
      `|^(?:${pattern}) ?설정(?: ?열어(?: ?줘)?)?$` +
      `|^(?:打开|打開|開啟)? ?(?:${pattern}) ?的? ?(?:设置|設定)$`,
    "iu",
  );
  return dynamic.test(cleaned);
}
// An AI that has nothing to add says “Done”, in any language, or names the step
// that people just watched, such as “Opened Chrome.” Anything else can be an
// answer, however short: “15”, “Yes” or “Clicked 6 times”.
const doneWords = new Set(
  [
    ...Object.values(phrases).map(({ done }) => done),
    ...["all done", "all set", "it's done", "that's done", "finished"],
    ...["completed", "ok", "okay", "hecho", "feito", "c'est fait", "fertig"],
    ...["gedaan", "zrobione", "сделано", "完了しました", "完了です"],
    ...["완료했습니다", "완료되었습니다", "已完成", "完成了"],
  ].map(normalize),
);
const didStep =
  /^(?:i(?:'ve| have)? )?(?:just )?(?:opened|closed|clicked|pressed|scrolled|typed|switched|moved|minimized|maximized|started|stopped)(?: [\p{L}\p{M}'-]+){0,4}$/u;
const nothingToAdd = (text) => {
  const words = normalize(text);
  return !/[?？؟]/.test(text) && (doneWords.has(words) || didStep.test(words));
};
// Never fuzzy-match a transcript or treat a fragment of a request as an action.
// Keep the phrasebook limited to scroll and opening two known applications.
const shortcuts = new Map();
for (const [code, row] of Object.entries(phrases)) {
  for (const command of ["up", "down", "calculator", "browser"]) {
    for (const text of [row[command]].flat()) {
      const key = normalize(text);
      const prior = shortcuts.get(key);
      if (prior && prior.command !== command)
        throw Error("Conflicting shortcut: " + text);
      if (!prior) shortcuts.set(key, { command, languages: new Set() });
      shortcuts.get(key).languages.add(shortcutLanguage(code));
    }
  }
}
function quickCommand(text, language) {
  const hit = shortcuts.get(normalize(text));
  if (!hit) return;
  const id = languageCode(language);
  if (
    id !== "auto" &&
    !hit.languages.has(shortcutLanguage(id)) &&
    !hit.languages.has("en")
  )
    return;
  if (hit.command === "up" || hit.command === "down")
    return { action: "scroll", dy: hit.command === "up" ? -600 : 600 };
  return { action: "open", text: hit.command };
}
let catalog;
function languageCatalog() {
  catalog ??= [...supported]
    .map((id) => {
      const label = name(id);
      const native = new Intl.DisplayNames(id, {
        type: "language",
        fallback: "none",
      }).of(id);
      const row = phrases[phraseId(id)];
      const examples =
        row &&
        [row.down, row.up, row.calculator, row.browser].map((s) =>
          Array.isArray(s) ? s[0] : s,
        );
      const status = row && {
        listening: row.listening,
        working: row.working,
        done: row.done,
      };
      return {
        id,
        label,
        native,
        whisper: !!whisperLanguage(id),
        examples,
        status,
      };
    })
    .sort((a, b) => a.label.localeCompare(b.label, "en"));
  return catalog;
}
module.exports = {
  DEFAULT_ASSISTANT_NAME,
  defaultAssistantName,
  resolveAssistantName,
  assistantNameTokens,
  languageCatalog,
  nothingToAdd,
  languageInstructions,
  languageCode,
  whisperLanguage,
  once,
  spoken,
  withoutCommandPrefix,
  withoutTrailingPunctuation,
  spokenStop,
  quickCommand,
  stopsListening,
  settingsCommand,
  afterName,
  almostName,
  onlyName,
};
