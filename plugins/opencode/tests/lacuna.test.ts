import { describe, expect, test } from "bun:test"
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join, resolve } from "node:path"
import {
  LacunaGuardController,
  type ReviewDecision,
  type ReviewRequestPayload,
} from "../src/lacuna.js"

const PLUGIN_ROOT = resolve(import.meta.dir, "..")
const REPO_ROOT = resolve(PLUGIN_ROOT, "..", "..")

function createFakeLacuna(opts: { supportServe?: boolean; zeroSpanBlock?: boolean } = {}) {
  const supportServe = opts.supportServe !== false
  const zeroSpanBlock = opts.zeroSpanBlock === true
  const dir = mkdtempSync(join(tmpdir(), "lacuna-opencode-test-"))
  const logFile = join(dir, "invocations.log")
  const binPath = join(dir, "fake-lacuna")
  const script = `#!/usr/bin/env python3
import json, os, sys

with open(${JSON.stringify(logFile)}, "a", encoding="utf-8") as lf:
    lf.write(json.dumps({"pid": os.getpid(), "argv": sys.argv[1:]}) + "\\n")

args = sys.argv[1:]
if "--version" in args:
    print("lacuna 1.1.2")
    raise SystemExit(0)

def scan(text):
    if ${zeroSpanBlock ? "True" : "False"} and "SUSPICIOUS" in text:
        return {
            "action": "block",
            "sanitized_text": text,
            "latency_ms": 8.0,
            "findings": [],
            "redaction_count": 0,
        }
    if "hunter2" in text:
        idx = text.index("hunter2")
        return {
            "action": "redact",
            "sanitized_text": text.replace("hunter2", "<REDACTED_GENERIC_PASSWORD_SECRET_1>"),
            "latency_ms": 6.2,
            "findings": [{
                "label": "GENERIC_PASSWORD_SECRET",
                "severity": "high",
                "start": idx,
                "end": idx + 7,
                "confidence": 0.99,
                "source": "onnx_crf",
                "encoding": "raw",
                "secret_sha256_prefix": "f52fbd32b2b3b86f",
            }],
            "redaction_count": 1,
        }
    return {
        "action": "allow",
        "sanitized_text": text,
        "latency_ms": 5.0,
        "findings": [],
        "redaction_count": 0,
    }

if "--serve" in args:
    if not ${supportServe ? "True" : "False"}:
        print("unexpected --serve", file=sys.stderr)
        raise SystemExit(2)
    print(json.dumps({"ready": True, "version": "1.1.2"}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        with open(${JSON.stringify(logFile)}, "a", encoding="utf-8") as lf:
            lf.write(json.dumps({"serve_mode": req.get("mode"), "serve_context": req.get("context")}) + "\\n")
        out = scan(req["text"])
        out["id"] = req.get("id")
        print(json.dumps(out), flush=True)
    raise SystemExit(0)

raw = sys.stdin.read()
print(json.dumps(scan(raw)))
`
  writeFileSync(binPath, script, "utf8")
  chmodSync(binPath, 0o755)
  return {
    binPath,
    logFile,
    cleanup: () => rmSync(dir, { recursive: true, force: true }),
  }
}

describe("OpenCode CLI & Desktop Lacuna Plugin", () => {
  test("package.json and Desktop GUI manifest follow OpenCode v2 spec", () => {
    const pkg = JSON.parse(readFileSync(join(PLUGIN_ROOT, "package.json"), "utf8"))
    expect(pkg.exports["."]).toBe("./src/index.ts")
    expect(pkg.exports["./tui"]).toBe("./src/tui.ts")
    expect(pkg.exports["./gui-experimental"]).toBe("./gui/plugin.toml")
    expect(pkg.exports["./rpc"]).toBe("./src/rpc.ts")

    const toml = readFileSync(join(PLUGIN_ROOT, "gui", "plugin.toml"), "utf8")
    expect(toml).toContain('id = "lacuna"')
    expect(toml).toContain('contract = "1.22"')
    expect(toml).toContain('entry = "init.ts"')
    expect(toml).toContain('capabilities = ["server-rpc"]')
    expect(existsSync(join(PLUGIN_ROOT, "gui", "icons", "lacuna.svg"))).toBe(true)
  })

  test("interactive review flow works across TUI/Desktop clients with warm worker reuse and SHA-256 FP memory", async () => {
    const fake = createFakeLacuna({ supportServe: true })
    const asked: ReviewRequestPayload[] = []
    const decisions: ReviewDecision[] = ["redact", "block", "allow", "redact", "block"]

    const guard = new LacunaGuardController({
      mode: "ask",
      binaryPath: fake.binPath,
      onReviewRequested: (req) => {
        asked.push(req)
        const d = decisions.shift() ?? "block"
        // Simulate asynchronous user click in TUI/Desktop dialog
        setTimeout(() => guard.resolveReview(req.requestId, d), 5)
      },
    })

    try {
      guard.registerUi("desktop-1", "desktop")

      // 1. Clean prompt -> no review dialog
      const clean = await guard.evaluatePrompt("s1", "Explain linear-chain CRF decoding.")
      expect(clean.action).toBe("allow")
      expect(asked).toHaveLength(0)

      // 2. Secret prompt -> asks user -> Redact & send
      const red = await guard.evaluatePrompt("s1", 'Check login with password "hunter2"')
      expect(red.action).toBe("redact")
      expect(red.text).toBe('Check login with password "<REDACTED_GENERIC_PASSWORD_SECRET_1>"')
      expect(asked).toHaveLength(1)
      expect(asked[0].message).toContain("generic password secret (7 chars)")
      expect(asked[0].message).not.toContain("sha256:")
      expect(asked[0].message).not.toContain("hunter2")

      // 3. Secret prompt -> Cancel -> blocks
      const blk = await guard.evaluatePrompt("s1", 'smtp.login(user, "hunter2")')
      expect(blk.action).toBe("block")
      expect(blk.reason).not.toContain("hunter2")
      expect(asked).toHaveLength(2)

      // 4. Secret prompt -> Continue (false positive) -> allowed & remembered for s1
      const fp1 = await guard.evaluatePrompt("s1", 'password = "hunter2"')
      expect(fp1.action).toBe("allow")
      expect(asked).toHaveLength(3)

      // Repeated in s1 -> NO review dialog asked
      const fp2 = await guard.evaluatePrompt("s1", 'password = "hunter2"')
      expect(fp2.action).toBe("allow")
      expect(asked).toHaveLength(3)

      // Reset FP allowlist
      guard.configure({ resetFalsePositives: true })
      expect(guard.getStatus().fpAllowlistCount).toBe(0)

      // 5. Tool output -> Redact & continue (preserves structured result!)
      const toolRed = await guard.evaluateToolOutput(
        "s2",
        "read",
        { filePath: "/work/.env" },
        { content: "DB_PASS=hunter2\nPORT=3000\n" },
        false,
      )
      expect(toolRed.action).toBe("redact")
      expect(toolRed.updatedResult).toEqual({
        content: "DB_PASS=<REDACTED_GENERIC_PASSWORD_SECRET_1>\nPORT=3000\n",
      })
      expect(asked).toHaveLength(4)
      expect(asked[3].target).toBe("read (work/.env)")
      expect(asked[3].message).not.toContain("sha256:")
      expect(asked[3].message).not.toContain("hunter2")

      // 6. Tool error stderr -> Withhold
      const toolErr = await guard.evaluateToolOutput(
        "s2",
        "bash",
        { command: "curl -v" },
        "curl failed with password hunter2",
        true,
      )
      expect(toolErr.action).toBe("block")
      expect(toolErr.withholdMessage).toContain("bash (curl -v)")
      expect(toolErr.withholdMessage).not.toContain("sha256:")
      expect(toolErr.withholdMessage).not.toContain("hunter2")
      expect(asked).toHaveLength(5)

      // Verify warm worker stayed open ONCE across all scans
      const status = guard.getStatus()
      expect(status.engine).toContain("warm worker ready")
      expect(status.interactiveClients).toBe(1)
    } finally {
      guard.close()
      const invocations = readFileSync(fake.logFile, "utf8")
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l))
      const serveStarts = invocations.filter((x) => Array.isArray(x.argv) && x.argv.includes("--serve"))
      const oneShots = invocations.filter((x) => Array.isArray(x.argv) && x.argv.includes("--redact"))
      expect(serveStarts).toHaveLength(1)
      expect(oneShots).toHaveLength(0)
      fake.cleanup()
    }
  })

  test("headless mode skips UI wait, respects headlessAction, and throws clearly if binary lacks --serve", async () => {
    const fake = createFakeLacuna({ supportServe: true })
    const guard = new LacunaGuardController({
      mode: "ask",
      headlessAction: "redact",
      binaryPath: fake.binPath,
    })

    try {
      // No UI clients registered -> headless fallback applies immediately over warm --serve
      expect(guard.hasInteractiveUi()).toBe(false)
      const p = await guard.evaluatePrompt("h1", 'pw = "hunter2"')
      expect(p.action).toBe("redact")
      expect(p.text).toBe('pw = "<REDACTED_GENERIC_PASSWORD_SECRET_1>"')
      expect(guard.getStatus().engine).toContain("warm worker ready")
    } finally {
      guard.close()
      fake.cleanup()
    }

    const legacy = createFakeLacuna({ supportServe: false })
    const legacyGuard = new LacunaGuardController({
      mode: "redact",
      binaryPath: legacy.binPath,
    })
    try {
      await expect(legacyGuard.evaluatePrompt("h2", "hello world")).rejects.toThrow(
        "lacuna --serve handshake failed",
      )
    } finally {
      legacyGuard.close()
      legacy.cleanup()
    }
  })

  test("rubric-only 0-span detection marks hasSpans=false and fails safe", async () => {
    const fake = createFakeLacuna({ supportServe: true, zeroSpanBlock: true })
    const asked: ReviewRequestPayload[] = []
    const guard = new LacunaGuardController({
      mode: "ask",
      binaryPath: fake.binPath,
      onReviewRequested: (req) => {
        asked.push(req)
        guard.resolveReview(req.requestId, "redact")
      },
    })

    try {
      guard.registerUi("tui-1", "tui")
      const res = await guard.evaluatePrompt("z1", "SUSPICIOUS opaque blob")
      expect(asked).toHaveLength(1)
      expect(asked[0].hasSpans).toBe(false)
      // Even if caller passed "redact", 0 spans fails safe to block!
      expect(res.action).toBe("block")
    } finally {
      guard.close()
      fake.cleanup()
    }
  })

  test("block mode and headless block mode send fail-fast mode=block to lacuna --serve", async () => {
    const fake = createFakeLacuna({ supportServe: true })
    const guard = new LacunaGuardController({
      mode: "block",
      headlessAction: "block",
      binaryPath: fake.binPath,
    })

    try {
      await guard.evaluatePrompt("b1", "Clean prompt in block mode")
      await guard.evaluateToolOutput("b1", "read", { filePath: "/repo/a.txt" }, "Clean tool output", false)
      guard.configure({ mode: "ask" })
      // Still headless (no UI clients) + headlessAction=block -> mode=block
      await guard.evaluatePrompt("b1", "Clean headless ask prompt")
      // Register interactive UI -> ask mode uses mode=redact
      guard.registerUi("tui-1", "tui")
      await guard.evaluatePrompt("b1", "Clean interactive ask prompt")
    } finally {
      guard.close()
      const modes = readFileSync(fake.logFile, "utf8")
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l))
        .filter((x) => typeof x.serve_mode === "string")
        .map((x) => x.serve_mode)
      expect(modes).toEqual(["block", "block", "block", "redact"])
      fake.cleanup()
    }
  })

  test("sends 1-line shell context ONLY for Bash tool outputs (never Read, WebFetch, or prompts)", async () => {
    const fake = createFakeLacuna({ supportServe: true })
    const guard = new LacunaGuardController({
      mode: "redact",
      binaryPath: fake.binPath,
    })

    try {
      await guard.evaluatePrompt("ctx1", "Run git rev-parse HEAD")
      await guard.evaluateToolOutput(
        "ctx1",
        "read",
        { filePath: "/repo/tests/fixtures/mock_example.py" },
        { content: "clean file content" },
        false,
      )
      await guard.evaluateToolOutput(
        "ctx1",
        "webfetch",
        { url: "https://example.com/docs" },
        { content: "clean web page" },
        false,
      )
      await guard.evaluateToolOutput(
        "ctx1",
        "bash",
        { command: "git   rev-parse HEAD\necho ok" },
        { content: "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b" },
        false,
      )
    } finally {
      guard.close()
      const contexts = readFileSync(fake.logFile, "utf8")
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l))
        .filter((x) => "serve_context" in x)
        .map((x) => x.serve_context)
      expect(contexts).toEqual([null, null, null, "$ git rev-parse HEAD"])
      fake.cleanup()
    }
  })

  test("live end-to-end warm Rust lacuna --serve integration", async () => {
    const rsBin = join(REPO_ROOT, "rust-cli", "target", "release", "lacuna")
    const modelDir = join(REPO_ROOT, "checkpoints", "v9_onnx")
    if (!existsSync(rsBin) || !existsSync(modelDir)) return

    const prevModelDir = process.env.LACUNA_MODEL_DIR
    process.env.LACUNA_MODEL_DIR = modelDir
    const guard = new LacunaGuardController({
      mode: "redact",
      binaryPath: rsBin,
    })

    try {
      const clean = await guard.evaluatePrompt("live", "Explain linear-chain CRF decoding.")
      expect(clean.action).toBe("allow")

      const t0 = performance.now()
      const hero = await guard.evaluatePrompt(
        "live",
        "The branch is blue-falcon, the password is blue-falcon.",
      )
      const dtMs = performance.now() - t0
      expect(hero.action).toBe("redact")
      expect(hero.text).toContain("The branch is blue-falcon,")
      expect(hero.text).toContain("the password is <REDACTED_")
      expect(dtMs).toBeLessThan(250)

      guard.configure({ mode: "block" })
      const blk = await guard.evaluateToolOutput(
        "live",
        "bash",
        { command: "cat .env" },
        { content: "DATABASE_URL=postgres://admin:VelvetProd99!@db.internal:5432/app" },
        false,
      )
      expect(blk.action).toBe("block")
      expect(blk.withholdMessage).toContain("bash (cat .env)")
      expect(blk.withholdMessage).toContain("db connection uri")
      expect(blk.withholdMessage).not.toContain("sha256:")
      expect(blk.withholdMessage).not.toContain("VelvetProd99!")

      expect(guard.getStatus().engine).toContain("warm worker ready")
    } finally {
      guard.close()
      if (prevModelDir === undefined) delete process.env.LACUNA_MODEL_DIR
      else process.env.LACUNA_MODEL_DIR = prevModelDir
    }
  })

  test("live Rust lacuna --serve identifies line & safe context on BOTH prompt and tool calls with zero leakage", async () => {
    const rsBin = join(REPO_ROOT, "rust-cli", "target", "release", "lacuna")
    const modelDir = join(REPO_ROOT, "checkpoints", "v9_onnx")
    if (!existsSync(rsBin) || !existsSync(modelDir)) return

    const multiLine = [
      "APP_ENV=production",
      'DATABASE_URL="postgres://admin:VelvetProd99!@db.internal:5432/app" SMTP_PASS="nordic-falcon-842!"',
      "PORT=8080",
    ].join("\n")

    const prevModelDir = process.env.LACUNA_MODEL_DIR
    process.env.LACUNA_MODEL_DIR = modelDir
    const asked: ReviewRequestPayload[] = []
    const guard = new LacunaGuardController({
      mode: "ask",
      binaryPath: rsBin,
      onReviewRequested: (req) => {
        asked.push(req)
        guard.resolveReview(req.requestId, "block")
      },
    })

    try {
      guard.registerUi("desktop-live", "desktop")

      const pBlk = await guard.evaluatePrompt("live-id", multiLine)
      expect(pBlk.action).toBe("block")
      expect(pBlk.reason).toContain("Line 2")
      expect(pBlk.reason).toContain("DATABASE_URL=")
      expect(pBlk.reason).not.toContain("VelvetProd99!")
      expect(pBlk.reason).not.toContain("nordic-falcon-842!")

      const tBlk = await guard.evaluateToolOutput(
        "live-id",
        "read",
        { filePath: "/repo/deploy/prod/.env", offset: 100 },
        { content: multiLine },
        false,
      )
      expect(tBlk.action).toBe("block")
      expect(tBlk.withholdMessage).toContain("read (deploy/prod/.env)")
      expect(tBlk.withholdMessage).toContain("Line 101")
      expect(tBlk.withholdMessage).toContain("DATABASE_URL=")
      expect(tBlk.withholdMessage).not.toContain("sha256:")
      expect(tBlk.withholdMessage).not.toContain("VelvetProd99!")
      expect(tBlk.withholdMessage).not.toContain("nordic-falcon-842!")

      expect(asked).toHaveLength(2)
      expect(asked[0].message).toContain("Line 2")
      expect(asked[1].message).toContain("Line 101")
      for (const req of asked) {
        expect(req.message).toContain("DATABASE_URL=")
        expect(req.message).not.toContain("sha256:")
        expect(req.message).not.toContain("VelvetProd99!")
        expect(req.message).not.toContain("nordic-falcon-842!")
      }
    } finally {
      guard.close()
      if (prevModelDir === undefined) delete process.env.LACUNA_MODEL_DIR
      else process.env.LACUNA_MODEL_DIR = prevModelDir
    }
  })
})
