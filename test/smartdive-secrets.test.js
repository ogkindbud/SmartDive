const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { execFileSync } = require("node:child_process");

const {
  saveEncryptedApiKey,
  readEncryptedApiKey,
  hasGeminiApiKey,
  deleteEncryptedApiKey,
} = require("../app/smartdive-secrets");

test("saveEncryptedApiKey encrypts on disk with zero plaintext and round-trips in Node + Python", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "smartdive-sec-"));
  const keyFile = path.join(tmpDir, "smartdive.key");
  const fakeKey = "AIzaSy-Synthetic-Test-Key-9876543210";

  try {
    assert.equal(
      hasGeminiApiKey({ keyFile, envFile: path.join(tmpDir, ".env"), env: {} }),
      false,
    );

    const saved = saveEncryptedApiKey(fakeKey, keyFile);
    assert.equal(saved.file, keyFile);
    assert.ok(
      saved.format === "dpapi-v1" || saved.format === "aes-256-gcm-v1",
      `Unexpected format: ${saved.format}`,
    );

    const rawOnDisk = fs.readFileSync(keyFile, "utf8");
    assert.equal(
      rawOnDisk.includes(fakeKey),
      false,
      "Plaintext API key must never appear on disk",
    );

    // Node decrypt
    assert.equal(readEncryptedApiKey(keyFile), fakeKey);
    assert.equal(
      hasGeminiApiKey({ keyFile, envFile: path.join(tmpDir, ".env"), env: {} }),
      true,
    );

    // Python decrypt (cross-runtime DPAPI / AES-GCM interop)
    const pyOut = execFileSync(
      "python",
      [
        "-c",
        "import pathlib, sys, smartdive_stream as s; print(s.load_encrypted_api_key(pathlib.Path(sys.argv[1])))",
        keyFile,
      ],
      { cwd: path.join(__dirname, ".."), encoding: "utf8" },
    ).trim();
    assert.equal(pyOut, fakeKey);

    // Python encrypt -> Node decrypt
    const pyKey = "AIzaSy-Python-Saved-Secret-1234567890";
    execFileSync(
      "python",
      [
        "-c",
        "import pathlib, sys, smartdive_stream as s; s.save_encrypted_api_key(sys.argv[1], pathlib.Path(sys.argv[2]))",
        pyKey,
        keyFile,
      ],
      { cwd: path.join(__dirname, ".."), encoding: "utf8" },
    );
    const rawPyOnDisk = fs.readFileSync(keyFile, "utf8");
    assert.equal(rawPyOnDisk.includes(pyKey), false);
    assert.equal(readEncryptedApiKey(keyFile), pyKey);
  } finally {
    deleteEncryptedApiKey(keyFile);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("saveEncryptedApiKey rejects empty or placeholder keys", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "smartdive-sec-bad-"));
  const keyFile = path.join(tmpDir, "smartdive.key");
  try {
    for (const bad of ["", "   ", "KEY", "YOUR_API_KEY_HERE", "short", "bad\nkey123456789"]) {
      assert.throws(() => saveEncryptedApiKey(bad, keyFile));
    }
    assert.equal(fs.existsSync(keyFile), false);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
