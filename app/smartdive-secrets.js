const crypto = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const DEFAULT_KEY_FILE = path.join(__dirname, "..", "smartdive.key");
const DEFAULT_ENV_FILE = path.join(__dirname, "..", ".env");
const DPAPI_ENTROPY = Buffer.from("SmartDive-Gemini-Key-v1", "utf8");
const DPAPI_DESCRIPTION = "SmartDive Gemini API Key";
const CRYPTPROTECT_UI_FORBIDDEN = 0x1;

const PLACEHOLDERS = new Set([
  "",
  "KEY",
  "YOUR_KEY",
  "YOUR_API_KEY",
  "YOUR_API_KEY_HERE",
  "REPLACE_ME",
]);

let dpapiApi = null;
function getDpapi() {
  if (process.platform !== "win32") return null;
  if (dpapiApi) return dpapiApi;
  const koffi = require("koffi");
  const crypt32 = koffi.load("crypt32.dll");
  const kernel32 = koffi.load("kernel32.dll");
  const DATA_BLOB = koffi.struct("SMARTDIVE_DATA_BLOB", {
    cbData: "uint32",
    pbData: "void *",
  });
  const CryptProtectData = crypt32.func(
    "int __stdcall CryptProtectData(SMARTDIVE_DATA_BLOB *pDataIn, const char16_t *szDataDescr, SMARTDIVE_DATA_BLOB *pOptionalEntropy, void *pvReserved, void *pPromptStruct, uint32 dwFlags, _Out_ SMARTDIVE_DATA_BLOB *pDataOut)",
  );
  const CryptUnprotectData = crypt32.func(
    "int __stdcall CryptUnprotectData(SMARTDIVE_DATA_BLOB *pDataIn, void *ppszDataDescr, SMARTDIVE_DATA_BLOB *pOptionalEntropy, void *pvReserved, void *pPromptStruct, uint32 dwFlags, _Out_ SMARTDIVE_DATA_BLOB *pDataOut)",
  );
  const LocalFree = kernel32.func("void * __stdcall LocalFree(void *hMem)");
  dpapiApi = { koffi, CryptProtectData, CryptUnprotectData, LocalFree };
  return dpapiApi;
}

function isUsableKey(value) {
  if (typeof value !== "string") return false;
  const trimmed = value.trim();
  if (!trimmed || trimmed.length < 10) return false;
  if (PLACEHOLDERS.has(trimmed.toUpperCase())) return false;
  if (/[\r\n]/.test(trimmed)) return false;
  return true;
}

function deriveFallbackKey(salt) {
  const material = `${os.userInfo().username}@${os.hostname()}:SmartDive-Gemini-Key-v1`;
  return crypto.scryptSync(material, salt, 32);
}

function encryptSecret(plaintext) {
  if (typeof plaintext !== "string" || !plaintext.length) {
    throw new Error("Cannot encrypt empty secret.");
  }
  const plainBuf = Buffer.from(plaintext, "utf8");
  const dpapi = getDpapi();
  if (dpapi) {
    const outBlob = {};
    const ok = dpapi.CryptProtectData(
      { cbData: plainBuf.length, pbData: plainBuf },
      DPAPI_DESCRIPTION,
      { cbData: DPAPI_ENTROPY.length, pbData: DPAPI_ENTROPY },
      null,
      null,
      CRYPTPROTECT_UI_FORBIDDEN,
      outBlob,
    );
    if (!ok || !outBlob.pbData || !outBlob.cbData) {
      throw new Error("Windows DPAPI encryption failed.");
    }
    try {
      const cipherBuf = Buffer.from(
        dpapi.koffi.decode(outBlob.pbData, "uint8", outBlob.cbData),
      );
      return {
        format: "dpapi-v1",
        ciphertext: cipherBuf.toString("base64"),
        updated_at: new Date().toISOString(),
      };
    } finally {
      dpapi.LocalFree(outBlob.pbData);
    }
  }

  // Cross-platform fallback: AES-256-GCM
  const salt = crypto.randomBytes(16);
  const iv = crypto.randomBytes(12);
  const key = deriveFallbackKey(salt);
  const cipher = crypto.createCipheriv("aes-256-gcm", key, iv);
  const encrypted = Buffer.concat([cipher.update(plainBuf), cipher.final()]);
  const tag = cipher.getAuthTag();
  return {
    format: "aes-256-gcm-v1",
    salt: salt.toString("base64"),
    iv: iv.toString("base64"),
    tag: tag.toString("base64"),
    ciphertext: encrypted.toString("base64"),
    updated_at: new Date().toISOString(),
  };
}

function decryptSecret(envelope) {
  if (!envelope || typeof envelope !== "object") return null;
  if (envelope.format === "dpapi-v1") {
    const dpapi = getDpapi();
    if (!dpapi || typeof envelope.ciphertext !== "string") return null;
    const cipherBuf = Buffer.from(envelope.ciphertext, "base64");
    if (!cipherBuf.length) return null;
    const outBlob = {};
    const ok = dpapi.CryptUnprotectData(
      { cbData: cipherBuf.length, pbData: cipherBuf },
      null,
      { cbData: DPAPI_ENTROPY.length, pbData: DPAPI_ENTROPY },
      null,
      null,
      CRYPTPROTECT_UI_FORBIDDEN,
      outBlob,
    );
    if (!ok || !outBlob.pbData || !outBlob.cbData) return null;
    try {
      const plainBuf = Buffer.from(
        dpapi.koffi.decode(outBlob.pbData, "uint8", outBlob.cbData),
      );
      return plainBuf.toString("utf8");
    } finally {
      dpapi.LocalFree(outBlob.pbData);
    }
  }

  if (envelope.format === "aes-256-gcm-v1") {
    try {
      const salt = Buffer.from(envelope.salt, "base64");
      const iv = Buffer.from(envelope.iv, "base64");
      const tag = Buffer.from(envelope.tag, "base64");
      const encrypted = Buffer.from(envelope.ciphertext, "base64");
      const key = deriveFallbackKey(salt);
      const decipher = crypto.createDecipheriv("aes-256-gcm", key, iv);
      decipher.setAuthTag(tag);
      const plain = Buffer.concat([
        decipher.update(encrypted),
        decipher.final(),
      ]);
      return plain.toString("utf8");
    } catch {
      return null;
    }
  }
  return null;
}

function saveEncryptedApiKey(rawKey, keyFile = DEFAULT_KEY_FILE) {
  if (typeof rawKey !== "string") {
    throw new Error("Please enter a valid Google Gemini API key.");
  }
  const trimmed = rawKey.trim();
  if (!isUsableKey(trimmed)) {
    throw new Error("Please enter a valid Google Gemini API key.");
  }
  const envelope = encryptSecret(trimmed);
  const tmpFile = `${keyFile}.tmp-${process.pid}-${Date.now()}`;
  const payload = JSON.stringify(envelope, null, 2) + "\n";
  fs.writeFileSync(tmpFile, payload, { encoding: "utf8", mode: 0o600 });
  fs.renameSync(tmpFile, keyFile);
  return { file: keyFile, format: envelope.format };
}

function readEncryptedApiKey(keyFile = DEFAULT_KEY_FILE) {
  try {
    if (!fs.existsSync(keyFile)) return null;
    const raw = fs.readFileSync(keyFile, "utf8");
    const parsed = JSON.parse(raw);
    const decrypted = decryptSecret(parsed);
    return isUsableKey(decrypted) ? decrypted.trim() : null;
  } catch {
    return null;
  }
}

function readDotenvApiKey(envFile = DEFAULT_ENV_FILE) {
  try {
    if (!fs.existsSync(envFile)) return null;
    const raw = fs.readFileSync(envFile, "utf8").replace(/^\uFEFF/, "");
    const found = {};
    for (const rawLine of raw.split(/\r?\n/)) {
      let line = rawLine.trim();
      if (!line || line.startsWith("#")) continue;
      if (line.startsWith("export ")) line = line.slice(7).trim();
      const idx = line.indexOf("=");
      if (idx <= 0) continue;
      const k = line.slice(0, idx).trim();
      let v = line.slice(idx + 1).trim();
      if (
        v.length >= 2 &&
        v[0] === v[v.length - 1] &&
        (v[0] === '"' || v[0] === "'")
      ) {
        v = v.slice(1, -1).trim();
      }
      if ((k === "GEMINI_API_KEY" || k === "GOOGLE_API_KEY") && isUsableKey(v)) {
        found[k] = v;
      }
    }
    return found.GEMINI_API_KEY || found.GOOGLE_API_KEY || null;
  } catch {
    return null;
  }
}

function hasGeminiApiKey({
  keyFile = DEFAULT_KEY_FILE,
  envFile = DEFAULT_ENV_FILE,
  env = process.env,
} = {}) {
  if (isUsableKey(env?.GEMINI_API_KEY) || isUsableKey(env?.GOOGLE_API_KEY)) {
    return true;
  }
  if (readEncryptedApiKey(keyFile)) return true;
  if (readDotenvApiKey(envFile)) return true;
  return false;
}

function deleteEncryptedApiKey(keyFile = DEFAULT_KEY_FILE) {
  try {
    if (fs.existsSync(keyFile)) fs.unlinkSync(keyFile);
    return true;
  } catch {
    return false;
  }
}

module.exports = {
  DEFAULT_KEY_FILE,
  DEFAULT_ENV_FILE,
  isUsableKey,
  encryptSecret,
  decryptSecret,
  saveEncryptedApiKey,
  readEncryptedApiKey,
  readDotenvApiKey,
  hasGeminiApiKey,
  deleteEncryptedApiKey,
};
