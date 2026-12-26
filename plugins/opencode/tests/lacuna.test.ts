import { describe, expect, mock, test } from "bun:test"
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join, resolve } from "node:path"
import {
  LacunaGuardController,
  type GuardStatusPayload,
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
    const svgPath = join(PLUGIN_ROOT, "gui", "icons", "lacuna.svg")
    expect(existsSync(svgPath)).toBe(true)
    const svg = readFileSync(svgPath, "utf8")
    expect(svg).toContain('fill="currentColor"')
    expect(svg).not.toContain("<clipPath")
    expect(svg).not.toContain("url(#")
    expect(svg.length).toBeLessThan(1024)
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

  test("headless mode skips UI wait, respects headlessAction, and surfaces legacy binary error without crashing prompts", async () => {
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
      expect(guard.getStatus().engineError).toBeUndefined()
    } finally {
      guard.close()
      fake.cleanup()
    }

    const legacy = createFakeLacuna({ supportServe: false })
    const statusUpdates: GuardStatusPayload[] = []
    const legacyGuard = new LacunaGuardController({
      mode: "redact",
      binaryPath: legacy.binPath,
      onStatusChanged: (s) => {
        statusUpdates.push(s)
      },
    })
    try {
      // Direct client.scan() surfaces the clear handshake error
      await expect(legacyGuard.client.scan("hello world")).rejects.toThrow(
        "lacuna --serve handshake failed",
      )
      // evaluatePrompt() must NOT throw HTTP 500 into OpenCode Desktop's infinite retry outbox
      const res = await legacyGuard.evaluatePrompt("h2", "hello world")
      expect(res.action).toBe("allow")
      const st = legacyGuard.getStatus()
      expect(st.engineError).toContain("lacuna --serve handshake failed")
      expect(st.engineError).toContain("requires lacuna >= 1.3.0")
      expect(statusUpdates.some((s) => Boolean(s.engineError))).toBe(true)
    } finally {
      legacyGuard.close()
      legacy.cleanup()
    }
  })

  test("askInteractiveUi times out safely to headlessAction if registered UI never responds", async () => {
    const fake = createFakeLacuna({ supportServe: true })
    const guard = new LacunaGuardController({
      mode: "ask",
      headlessAction: "block",
      binaryPath: fake.binPath,
      reviewTimeoutMs: 40,
      onReviewRequested: () => {
        // Deliberately never call resolveReview (simulates crashed/disconnected UI)
      },
    })

    try {
      guard.registerUi("stale-desktop", "desktop")
      const res = await guard.evaluatePrompt("t1", 'password = "hunter2"')
      expect(res.action).toBe("block")
      expect(guard.listPendingReviews()).toHaveLength(0)
    } finally {
      guard.close()
      fake.cleanup()
    }
  })

  test("deduplicates OpenCode Desktop 15s HTTP 499 retries by messageID and caches decisions across backoff gaps", async () => {
    const fake = createFakeLacuna({ supportServe: true })
    const asked: ReviewRequestPayload[] = []
    let resolveFirstAsked!: () => void
    const firstAsked = new Promise<void>((r) => {
      resolveFirstAsked = r
    })
    const guard = new LacunaGuardController({
      mode: "ask",
      binaryPath: fake.binPath,
      onReviewRequested: (req) => {
        asked.push(req)
        resolveFirstAsked()
      },
    })

    try {
      guard.registerUi("desktop-1", "desktop")

      // Attempt #1 (initial POST /prompt) opens ONE dialog
      const attempt1 = guard.evaluatePrompt("s-retry", 'password = "hunter2"', "msg-499-1")
      await firstAsked
      expect(asked).toHaveLength(1)
      expect(guard.listPendingReviews()).toHaveLength(1)

      // Attempt #2 (retry with same messageID after 15s HTTP 499) re-attaches without a second dialog
      const attempt2 = guard.evaluatePrompt("s-retry", 'password = "hunter2"', "msg-499-1")
      await new Promise((r) => setTimeout(r, 50))
      expect(asked).toHaveLength(1)
      expect(guard.listPendingReviews()).toHaveLength(1)

      // User clicks "Redact & send" once -> both live retries resolve immediately
      expect(guard.resolveReview(asked[0].requestId, "redact")).toBe(true)
      const [res1, res2] = await Promise.all([attempt1, attempt2])
      expect(res1.action).toBe("redact")
      expect(res2.action).toBe("redact")
      expect(res2.text).toBe('password = "<REDACTED_GENERIC_PASSWORD_SECRET_1>"')

      // Attempt #3 arriving after user clicked during 5s retry backoff uses cached decision (no 2nd popup)
      const res3 = await guard.evaluatePrompt("s-retry", 'password = "hunter2"', "msg-499-1")
      expect(res3.action).toBe("redact")
      expect(asked).toHaveLength(1)
      expect(guard.getStatus().stats.promptsScanned).toBe(1)
    } finally {
      guard.close()
      fake.cleanup()
    }
  })

  test("OpenCode Desktop GUI routes resolveReview via Sessions.Get and fans out when ev.directory is absent", async () => {
    const resolveAttempts: Array<{ directory?: string; requestId: string }> = []
    const eventHandlers = new Map<string, Array<(ev: unknown) => void>>()

    const prevTask = (globalThis as Record<string, unknown>).task
    ;(globalThis as Record<string, unknown>).task = {
      spawn(fn: () => Promise<void> | void) {
        void Promise.resolve().then(fn)
        return { cancel() {} }
      },
    }

    let capturedWindowFactory: ((ctx: any) => void) | null = null
    mock.module("@opencode/plugin", () => ({
      default: {
        defineWindow(fn: (ctx: any) => void) {
          capturedWindowFactory = fn
          return fn
        },
      },
    }))
    mock.module("@opencode/ui", () => ({
      default: {
        col: (props: any, children?: any) => ({ kind: "col", props, children }),
        row: (props: any, children?: any) => ({ kind: "row", props, children }),
        frame: (props: any, children?: any) => ({ kind: "frame", props, children }),
        text: (text: string, props?: any) => ({ kind: "text", text, props }),
        badge: (props: any) => ({ kind: "badge", props }),
        button: (props: any) => ({ kind: "button", props }),
      },
    }))

    try {
      await import(`../gui/init.ts?fanout=${Date.now()}`)
      const baseStatus: GuardStatusPayload = {
        enabled: true,
        mode: "ask",
        headlessAction: "block",
        guardToolOutputs: true,
        binary: "lacuna 1.3.0",
        engine: "warm worker ready",
        interactiveClients: 1,
        fpAllowlistCount: 0,
        stats: {
          promptsScanned: 0,
          toolsScanned: 0,
          secretsDetected: 0,
          redacted: 0,
          blocked: 0,
          falsePositivesAllowed: 0,
        },
      }

      const fakeCtx = {
        GetService(name: string) {
          if (name === "Server") {
            return {
              IsLive: () => true,
              Connected: { Connect: () => {} },
              OnEvent: (prefix: string) => ({
                Connect: (cb: (ev: unknown) => void) => {
                  const list = eventHandlers.get(prefix) || []
                  list.push(cb)
                  eventHandlers.set(prefix, list)
                },
              }),
              RpcAsync: async (
                _rpcId: string,
                method: string,
                input?: Record<string, unknown>,
                options?: { directory?: string },
              ) => {
                if (method === "resolveReview") {
                  resolveAttempts.push({
                    directory: options?.directory,
                    requestId: String(input?.requestId || ""),
                  })
                  // Only `/work/real-project` owns `lacuna-req-fanout`
                  const ok = options?.directory === "/work/real-project"
                  return { ok: true, status: 200, json: { output: { resolved: ok } }, text: "" }
                }
                if (method === "listPending") {
                  return { ok: true, status: 200, json: { output: { items: [] } }, text: "" }
                }
                return { ok: true, status: 200, json: { output: baseStatus }, text: "" }
              },
            }
          }
          if (name === "Dialog") {
            return { SelectAsync: async () => "redact" }
          }
          if (name === "Toast") {
            return { Success: () => {}, Info: () => {}, Error: () => {} }
          }
          if (name === "Layout") {
            return { TogglePanel: () => {} }
          }
          if (name === "Sessions") {
            return {
              Routed: () => ({ serverId: "local", directory: "/work/active-project" }),
              Open: () => [
                { serverId: "local", directory: "/work/active-project" },
                { serverId: "local", directory: "/work/real-project" },
              ],
              Get: (sid: string) =>
                sid === "ses-known" ? { serverId: "local", directory: "/work/real-project" } : null,
              RoutedChanged: { Connect: () => {} },
            }
          }
          if (name === "Composer") {
            return { Directory: () => "/work/active-project" }
          }
          return {}
        },
        CreateSignal: () => ({ Fire: () => {}, Version: () => 0 }),
        Disposing: { Connect: () => {} },
        AddTitlebarItem: () => ({ Refresh: () => {}, Withdraw: () => {} }),
        AddCommand: () => ({ Refresh: () => {}, Withdraw: () => {} }),
        AddPanel: () => ({ Refresh: () => {}, Withdraw: () => {} }),
        AddSettingsPage: () => ({ Refresh: () => {}, Withdraw: () => {} }),
      }

      capturedWindowFactory!(fakeCtx)
      await new Promise((r) => setTimeout(r, 20))

      // Case 1: ev.directory missing, Sessions.Get resolves exact directory on first try
      for (const cb of eventHandlers.get("rpc.lacuna.reviewRequested") || []) {
        cb({
          type: "rpc.lacuna.reviewRequested",
          serverId: "local",
          data: {
            requestId: "lacuna-req-known",
            sessionID: "ses-known",
            kind: "prompt",
            target: "your prompt",
            summary: "password",
            message: "msg",
            hasSpans: true,
          },
        })
      }
      await new Promise((r) => setTimeout(r, 25))
      expect(resolveAttempts).toEqual([
        { directory: "/work/real-project", requestId: "lacuna-req-known" },
      ])

      // Case 2: ev.directory missing AND Sessions.Get unknown -> falls back to fanout across registered workspaces
      resolveAttempts.length = 0
      for (const cb of eventHandlers.get("rpc.lacuna.reviewRequested") || []) {
        cb({
          type: "rpc.lacuna.reviewRequested",
          serverId: "local",
          data: {
            requestId: "lacuna-req-fanout",
            sessionID: "ses-unknown",
            kind: "prompt",
            target: "your prompt",
            summary: "password",
            message: "msg",
            hasSpans: true,
          },
        })
      }
      await new Promise((r) => setTimeout(r, 25))
      expect(resolveAttempts.map((a) => a.directory)).toEqual([
        "/work/active-project",
        "/work/real-project",
      ])
    } finally {
      if (prevTask === undefined) delete (globalThis as Record<string, unknown>).task
      else (globalThis as Record<string, unknown>).task = prevTask
    }
  })

  test("OpenCode Desktop custom review dialog renders structured finding cards with <REDACTED> highlighting and 1-click actions", async () => {
    const resolvedCalls: Array<{ requestId: string; decision: string }> = []
    const eventHandlers = new Map<string, Array<(ev: unknown) => void>>()
    let dialogSpec: any = null
    let dialogOpenCount = 0
    let dialogCloseCount = 0

    const prevTask = (globalThis as Record<string, unknown>).task
    ;(globalThis as Record<string, unknown>).task = {
      spawn(fn: () => Promise<void> | void) {
        void Promise.resolve().then(fn)
        return { cancel() {} }
      },
    }

    let capturedWindowFactory: ((ctx: any) => void) | null = null
    mock.module("@opencode/plugin", () => ({
      default: {
        defineWindow(fn: (ctx: any) => void) {
          capturedWindowFactory = fn
          return fn
        },
      },
    }))
    mock.module("@opencode/ui", () => ({
      default: {
        col: (props: any, children?: any) => ({ kind: "col", props, children }),
        row: (props: any, children?: any) => ({ kind: "row", props, children }),
        frame: (props: any, children?: any) => ({ kind: "frame", props, children }),
        text: (text: string, props?: any) => ({ kind: "text", text, props }),
        rich: (items: any, props?: any) => ({ kind: "rich", items, props }),
        badge: (props: any) => ({ kind: "badge", props }),
        button: (props: any) => ({ kind: "button", props }),
        divider: (props?: any) => ({ kind: "divider", props }),
        dialogHeader: (props: any) => ({ kind: "dialogHeader", props }),
      },
    }))

    function findButton(node: any, text: string): any {
      if (!node || typeof node !== "object") return null
      if (node.kind === "button" && node.props?.text === text) return node
      if (Array.isArray(node.children)) {
        for (const ch of node.children) {
          const hit = findButton(ch, text)
          if (hit) return hit
        }
      }
      return null
    }

    try {
      await import(`../gui/init.ts?customdialog=${Date.now()}`)
      let sigVer = 0
      const fakeCtx = {
        GetService(name: string) {
          if (name === "Server") {
            return {
              IsLive: () => true,
              Connected: { Connect: () => {} },
              OnEvent: (prefix: string) => ({
                Connect: (cb: (ev: unknown) => void) => {
                  const list = eventHandlers.get(prefix) || []
                  list.push(cb)
                  eventHandlers.set(prefix, list)
                },
              }),
              RpcAsync: async (_rpcId: string, method: string, input?: Record<string, unknown>) => {
                if (method === "resolveReview") {
                  resolvedCalls.push({
                    requestId: String(input?.requestId || ""),
                    decision: String(input?.decision || ""),
                  })
                  return { ok: true, status: 200, json: { output: { resolved: true } }, text: "" }
                }
                if (method === "listPending") {
                  return { ok: true, status: 200, json: { output: { items: [] } }, text: "" }
                }
                return {
                  ok: true,
                  status: 200,
                  json: {
                    output: {
                      enabled: true,
                      mode: "ask",
                      headlessAction: "block",
                      guardToolOutputs: true,
                      binary: "lacuna 1.3.0",
                      engine: "warm worker ready",
                      interactiveClients: 1,
                      fpAllowlistCount: 0,
                      stats: {
                        promptsScanned: 0,
                        toolsScanned: 0,
                        secretsDetected: 0,
                        redacted: 0,
                        blocked: 0,
                        falsePositivesAllowed: 0,
                      },
                    },
                  },
                  text: "",
                }
              },
            }
          }
          if (name === "Dialog") {
            return {
              Open: () => {
                dialogOpenCount += 1
              },
              Close: () => {
                dialogCloseCount += 1
              },
              SelectAsync: async () => {
                throw new Error("Should use custom dialog, not SelectAsync")
              },
            }
          }
          if (name === "Toast") {
            return { Success: () => {}, Info: () => {}, Error: () => {} }
          }
          if (name === "Layout") {
            return { TogglePanel: () => {} }
          }
          if (name === "Sessions") {
            return {
              Routed: () => ({ serverId: "local", directory: "/work/proj" }),
              Open: () => [],
              Get: () => ({ serverId: "local", directory: "/work/proj" }),
              RoutedChanged: { Connect: () => {} },
            }
          }
          if (name === "Composer") {
            return { Directory: () => "/work/proj" }
          }
          return {}
        },
        CreateSignal: () => ({
          Fire: () => {
            sigVer += 1
          },
          Version: () => sigVer,
        }),
        Disposing: { Connect: () => {} },
        AddDialog: (spec: any) => {
          dialogSpec = spec
          return { Refresh: () => {}, Withdraw: () => {} }
        },
        AddTitlebarItem: () => ({ Refresh: () => {}, Withdraw: () => {} }),
        AddCommand: () => ({ Refresh: () => {}, Withdraw: () => {} }),
        AddPanel: () => ({ Refresh: () => {}, Withdraw: () => {} }),
        AddSettingsPage: () => ({ Refresh: () => {}, Withdraw: () => {} }),
      }

      const fakeView = {
        Memo: (_k: string, _v: unknown, build: () => unknown) => build(),
        Handler: (fn: unknown) => fn,
      }

      capturedWindowFactory!(fakeCtx)
      await new Promise((r) => setTimeout(r, 20))
      expect(dialogSpec).not.toBeNull()

      // Emit a structured 2-finding review request
      for (const cb of eventHandlers.get("rpc.lacuna.reviewRequested") || []) {
        cb({
          type: "rpc.lacuna.reviewRequested",
          serverId: "local",
          directory: "/work/proj",
          data: {
            requestId: "lacuna-req-ui-1",
            sessionID: "ses-ui",
            kind: "prompt",
            target: "your prompt",
            summary: "db connection uri, generic password secret",
            message: "fallback text",
            hasSpans: true,
            totalFindings: 2,
            findings: [
              {
                label: "db connection uri",
                severity: "critical",
                line: 4,
                charLength: 51,
                snippet: "DATABASE_URL=<REDACTED>",
              },
              {
                label: "generic password secret",
                severity: "high",
                line: 5,
                charLength: 18,
                snippet: "SMTP_PASS=<REDACTED>",
              },
            ],
          },
        })
      }
      await new Promise((r) => setTimeout(r, 20))
      expect(dialogOpenCount).toBe(1)

      const tree = dialogSpec.render(fakeView, {})
      const json = JSON.stringify(tree)
      expect(json).toContain('"title":"2 secrets detected"')
      expect(json).toContain('"text":"Line 4"')
      expect(json).toContain('"text":"Db Connection Uri"')
      expect(json).toContain('"variant":"danger"')
      expect(json).toContain('"text":"<REDACTED>","color":"status-warning"')
      expect(json).toContain('"text":"51 chars"')
      expect(json).toContain('"text":"18 chars"')

      // Clicking "Redact & send" resolves in 1 click and closes modal
      const redactBtn = findButton(tree, "Redact & send")
      expect(redactBtn).not.toBeNull()
      redactBtn.props.onPress({})
      await new Promise((r) => setTimeout(r, 20))
      expect(dialogCloseCount).toBe(1)
      expect(resolvedCalls).toEqual([{ requestId: "lacuna-req-ui-1", decision: "redact" }])

      // Dismissing a second modal via Esc/backdrop fails safe to "block"
      for (const cb of eventHandlers.get("rpc.lacuna.reviewRequested") || []) {
        cb({
          type: "rpc.lacuna.reviewRequested",
          serverId: "local",
          directory: "/work/proj",
          data: {
            requestId: "lacuna-req-ui-2",
            sessionID: "ses-ui",
            kind: "tool",
            target: "read (Default Project/.env)",
            summary: "generic password secret",
            message: "fallback",
            hasSpans: true,
            totalFindings: 1,
            findings: [
              {
                label: "generic password secret",
                severity: "high",
                line: 3,
                charLength: 18,
                snippet: "SMTP_PASS=<REDACTED>",
              },
            ],
          },
        })
      }
      await new Promise((r) => setTimeout(r, 20))
      dialogSpec.onDismiss()
      await new Promise((r) => setTimeout(r, 20))
      expect(resolvedCalls).toEqual([
        { requestId: "lacuna-req-ui-1", decision: "redact" },
        { requestId: "lacuna-req-ui-2", decision: "block" },
      ])
    } finally {
      if (prevTask === undefined) delete (globalThis as Record<string, unknown>).task
      else (globalThis as Record<string, unknown>).task = prevTask
    }
  })

  test("OpenCode Desktop GUI unwraps { output } RPC envelopes, routes multi-workspace reviews, and never crashes on partial status", async () => {
    const rpcCalls: Array<{
      rpcId: string
      method: string
      input: unknown
      options?: Record<string, unknown>
    }> = []
    const eventHandlers = new Map<string, Array<(ev: unknown) => void>>()
    const routedHandlers: Array<(session: unknown) => void> = []
    const connectedHandlers: Array<(connected: boolean) => void> = []
    const disposingHandlers: Array<() => void> = []
    const dialogPrompts: Array<Record<string, unknown>> = []
    const toasts: Array<{ kind: string; title: string; msg?: string }> = []
    let panelSpec: any = null
    let titlebarSpec: any = null
    let currentRouted: { serverId: string; directory: string } | null = {
      serverId: "local",
      directory: "/work/default-project",
    }

    const baseStatus: GuardStatusPayload = {
      enabled: true,
      mode: "ask",
      headlessAction: "block",
      guardToolOutputs: true,
      binary: "lacuna 1.3.0 (/usr/local/bin/lacuna)",
      engine: "warm worker ready (pid 42, 0 scan(s))",
      interactiveClients: 1,
      fpAllowlistCount: 0,
      stats: {
        promptsScanned: 2,
        toolsScanned: 5,
        secretsDetected: 1,
        redacted: 1,
        blocked: 0,
        falsePositivesAllowed: 0,
      },
    }

    let pendingItems: ReviewRequestPayload[] = []
    let nextStatusPayload: unknown = { output: baseStatus }
    let nextDialogDecision: string | null = "redact"

    const prevTask = (globalThis as Record<string, unknown>).task
    ;(globalThis as Record<string, unknown>).task = {
      spawn(fn: () => Promise<void> | void) {
        void Promise.resolve().then(fn)
        return { cancel() {} }
      },
    }

    let capturedWindowFactory: ((ctx: any) => void) | null = null
    mock.module("@opencode/plugin", () => ({
      default: {
        defineWindow(fn: (ctx: any) => void) {
          capturedWindowFactory = fn
          return fn
        },
      },
    }))
    mock.module("@opencode/ui", () => ({
      default: {
        col: (props: any, children?: any) => ({ kind: "col", props, children }),
        row: (props: any, children?: any) => ({ kind: "row", props, children }),
        frame: (props: any, children?: any) => ({ kind: "frame", props, children }),
        text: (text: string, props?: any) => ({ kind: "text", text, props }),
        badge: (props: any) => ({ kind: "badge", props }),
        button: (props: any) => ({ kind: "button", props }),
      },
    }))

    try {
      await import(`../gui/init.ts?test=${Date.now()}`)
      expect(capturedWindowFactory).not.toBeNull()

      let signalVersion = 0
      const fakeCtx = {
        GetService(name: string) {
          if (name === "Server") {
            return {
              IsLive: () => true,
              Connected: { Connect: (cb: (c: boolean) => void) => connectedHandlers.push(cb) },
              OnEvent: (prefix: string) => ({
                Connect: (cb: (ev: unknown) => void) => {
                  const list = eventHandlers.get(prefix) || []
                  list.push(cb)
                  eventHandlers.set(prefix, list)
                },
              }),
              RpcAsync: async (
                rpcId: string,
                method: string,
                input?: unknown,
                options?: Record<string, unknown>,
              ) => {
                rpcCalls.push({ rpcId, method, input, options })
                if (method === "registerUi" || method === "status" || method === "configure") {
                  return { ok: true, status: 200, json: nextStatusPayload, text: "" }
                }
                if (method === "listPending") {
                  const items = pendingItems.slice()
                  pendingItems = []
                  return { ok: true, status: 200, json: { output: { items } }, text: "" }
                }
                if (method === "resolveReview") {
                  return { ok: true, status: 200, json: { output: { resolved: true } }, text: "" }
                }
                return { ok: true, status: 200, json: { output: { ok: true } }, text: "" }
              },
            }
          }
          if (name === "Dialog") {
            return {
              SelectAsync: async (opts: Record<string, unknown>) => {
                dialogPrompts.push(opts)
                return nextDialogDecision
              },
            }
          }
          if (name === "Toast") {
            return {
              Success: (title: string, msg?: string) => toasts.push({ kind: "success", title, msg }),
              Info: (title: string, msg?: string) => toasts.push({ kind: "info", title, msg }),
              Error: (title: string, msg?: string) => toasts.push({ kind: "error", title, msg }),
            }
          }
          if (name === "Layout") {
            return { TogglePanel: () => {} }
          }
          if (name === "Sessions") {
            return {
              Routed: () => currentRouted,
              RoutedChanged: { Connect: (cb: (s: unknown) => void) => routedHandlers.push(cb) },
            }
          }
          if (name === "Composer") {
            return { Directory: () => currentRouted?.directory || "" }
          }
          return {}
        },
        CreateSignal: () => ({
          Fire: () => {
            signalVersion += 1
          },
          Version: () => signalVersion,
        }),
        Disposing: { Connect: (cb: () => void) => disposingHandlers.push(cb) },
        AddTitlebarItem: (spec: any) => {
          titlebarSpec = spec
          return { Refresh: () => {}, Withdraw: () => {} }
        },
        AddCommand: () => ({ Refresh: () => {}, Withdraw: () => {} }),
        AddPanel: (spec: any) => {
          panelSpec = spec
          return { Refresh: () => {}, Withdraw: () => {} }
        },
        AddSettingsPage: () => ({ Refresh: () => {}, Withdraw: () => {} }),
      }

      const fakeView = {
        Memo: (_k: string, _v: unknown, build: () => unknown) => build(),
        Handler: (fn: unknown) => fn,
      }

      capturedWindowFactory!(fakeCtx)
      await new Promise((r) => setTimeout(r, 20))

      // 1. registerUi sent with active routed workspace directory and { output } unwrapped cleanly
      expect(rpcCalls[0].method).toBe("registerUi")
      expect(rpcCalls[0].options).toEqual({
        server: "local",
        directory: "/work/default-project",
      })
      expect(titlebarSpec.show()).toEqual({ icon: "lacuna", label: "Lacuna · ask" })

      // 2. Panel renders without throwing and displays session counters (regression for init.ts:287)
      const tree = JSON.stringify(panelSpec.render(fakeView))
      expect(tree).toContain("Session: 2 prompts, 5 tools scanned")
      expect(tree).not.toContain('"variant":"secondary"')
      expect(tree).not.toContain('"variant":"default"')

      // 3. Partial / missing-stats RPC output never crashes render
      nextStatusPayload = { output: { enabled: true, mode: "redact" } }
      for (const cb of connectedHandlers) cb(true)
      await new Promise((r) => setTimeout(r, 20))
      expect(titlebarSpec.show()).toEqual({ icon: "lacuna", label: "Lacuna · redact" })
      expect(JSON.stringify(panelSpec.render(fakeView))).toContain("Session: 0 prompts, 0 tools scanned")

      // 4. Doubly-nested event payload + workspace routing for reviewRequested
      const reviewReq: ReviewRequestPayload = {
        requestId: "lacuna-req-99",
        sessionID: "ses_1",
        kind: "prompt",
        target: "your prompt",
        summary: "generic password secret",
        message: "Lacuna found 1 secret in your prompt",
        hasSpans: true,
      }
      for (const cb of eventHandlers.get("rpc.lacuna.reviewRequested") || []) {
        cb({
          type: "rpc.lacuna.reviewRequested",
          serverId: "local",
          directory: "/work/other-project",
          data: { data: reviewReq },
        })
      }
      await new Promise((r) => setTimeout(r, 20))
      expect(dialogPrompts).toHaveLength(1)
      const resolveCall = rpcCalls.find((c) => c.method === "resolveReview")
      expect(resolveCall?.input).toEqual({ requestId: "lacuna-req-99", decision: "redact" })
      expect(resolveCall?.options).toEqual({
        server: "local",
        directory: "/work/other-project",
      })

      // 5. Switching routed session registers the new workspace & recovers queued pending reviews
      pendingItems = [
        {
          requestId: "lacuna-req-100",
          sessionID: "ses_2",
          kind: "tool",
          target: "read (.env)",
          summary: "db connection uri",
          message: "Lacuna found 1 secret in read (.env)",
          hasSpans: true,
        },
      ]
      nextStatusPayload = {
        output: { ...baseStatus, engineError: "lacuna 1.1.2 too old — requires lacuna >= 1.3.0" },
      }
      nextDialogDecision = "block"
      currentRouted = { serverId: "local", directory: "/work/repo-b" }
      for (const cb of routedHandlers) cb(currentRouted)
      await new Promise((r) => setTimeout(r, 25))
      expect(titlebarSpec.show()).toEqual({ icon: "lacuna", label: "Lacuna · update needed" })
      expect(JSON.stringify(panelSpec.render(fakeView))).toContain("Lacuna CLI update required")
      expect(dialogPrompts).toHaveLength(2)

      // 6. Dispose unregisters all registered workspaces
      for (const cb of disposingHandlers) cb()
      await new Promise((r) => setTimeout(r, 20))
      const unregs = rpcCalls.filter((c) => c.method === "unregisterUi")
      expect(unregs.length).toBeGreaterThanOrEqual(2)
    } finally {
      if (prevTask === undefined) delete (globalThis as Record<string, unknown>).task
      else (globalThis as Record<string, unknown>).task = prevTask
    }
  })

  test("server plugin prompt block rewrites secret-bearing text and interrupts in context hook without throwing HTTP 500", async () => {
    const fake = createFakeLacuna({ supportServe: true })
    const hooks = new Map<string, (ev: any) => Promise<void> | void>()
    const interrupted: string[] = []

    mock.module("@opencode/plugin", () => ({
      Plugin: {
        define: (def: any) => def,
      },
      default: {
        defineWindow: (fn: any) => fn,
      },
    }))
    mock.module("@opencode/plugin/rpc", () => ({
      Rpc: {
        define: (spec: any) => spec,
      },
    }))

    let disposePlugin: (() => Promise<void>) | undefined
    try {
      const mod = await import(`../src/index.ts?test=${Date.now()}`)
      const pluginDef = mod.default
      disposePlugin = await pluginDef.setup({
        options: { mode: "block", binaryPath: fake.binPath },
        rpc: {
          register: async () => ({
            events: { emit: async () => {} },
            dispose: async () => {},
          }),
        },
        session: {
          hook: async (name: string, cb: (ev: any) => Promise<void> | void) => {
            hooks.set(name, cb)
            return { dispose: async () => {} }
          },
          interrupt: async ({ sessionID }: { sessionID: string }) => {
            interrupted.push(sessionID)
          },
          synthetic: async () => {},
        },
        tool: {
          hook: async () => ({ dispose: async () => {} }),
        },
        command: {
          transform: async () => ({ dispose: async () => {} }),
        },
      })

      const promptHook = hooks.get("prompt")
      const contextHook = hooks.get("context")
      expect(promptHook).toBeDefined()
      expect(contextHook).toBeDefined()

      // Secret prompt in block mode must NOT throw (throwing returns HTTP 500 -> Desktop infinite retry)
      const blockedEv = {
        sessionID: "ses-block-1",
        prompt: { text: 'My password is "hunter2"' },
      }
      await promptHook!(blockedEv)
      expect(blockedEv.prompt.text).toContain("Lacuna blocked your prompt before inference")
      expect(blockedEv.prompt.text).not.toContain("hunter2")

      // Next context hook interrupts before any LLM HTTP call leaves the machine
      await contextHook!({ sessionID: "ses-block-1" })
      expect(interrupted).toEqual(["ses-block-1"])

      // Subsequent clean prompt is NOT interrupted
      const cleanEv = {
        sessionID: "ses-block-1",
        prompt: { text: "Explain CRF decoding." },
      }
      await promptHook!(cleanEv)
      expect(cleanEv.prompt.text).toBe("Explain CRF decoding.")
      await contextHook!({ sessionID: "ses-block-1" })
      expect(interrupted).toEqual(["ses-block-1"])
    } finally {
      if (disposePlugin) await disposePlugin()
      fake.cleanup()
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
    const modelDir = join(REPO_ROOT, "checkpoints", "v12_onnx")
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

      // Bash benign `$ <cmd>` disambiguation & header-bleed protection end-to-end
      const bashClean = await guard.evaluateToolOutput(
        "live",
        "bash",
        { command: "uuidgen" },
        { content: "550e8400-e29b-41d4-a716-446655440000\n" },
        false,
      )
      expect(bashClean.action).toBe("allow")

      const noBleed = await guard.evaluateToolOutput(
        "live",
        "bash",
        { command: "curl -u admin:VelvetProd99! https://api.example.com/health" },
        { content: '{"status":"ok","uptime":412}\n' },
        false,
      )
      expect(noBleed.action).toBe("allow")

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
    const modelDir = join(REPO_ROOT, "checkpoints", "v12_onnx")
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
      expect(asked[0].findings).toBeDefined()
      expect(asked[0].findings!.length).toBeGreaterThanOrEqual(2)
      expect(asked[0].findings![0].line).toBe(2)
      expect(asked[0].findings![0].snippet).toContain('DATABASE_URL="<REDACTED>"')
      expect(asked[1].message).toContain("Line 101")
      // Verify OpenCode `read` gutter (`1: ...`, `2: ...`) reports true file line numbers
      const openCodeReadOutput = [
        "Read file /repo/.env, lines 1-3",
        "1: APP_ENV=production",
        "2: DATABASE_URL=postgres://admin:VelvetProd99!@db.internal:5432/app",
        "3: SMTP_PASS=nordic-falcon-842!",
      ].join("\n")
      const ocRead = await guard.evaluateToolOutput(
        "live-id",
        "read",
        { path: "/repo/.env" },
        { content: [{ type: "text", text: openCodeReadOutput }] },
        false,
      )
      expect(ocRead.action).toBe("block")
      expect(asked[2].findings![0].line).toBe(2)
      expect(asked[2].findings![0].snippet).toBe("DATABASE_URL=<REDACTED>")
      expect(asked[2].findings![1].line).toBe(3)
      expect(asked[2].findings![1].snippet).toBe("SMTP_PASS=<REDACTED>")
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

  test("context hook guards resolved @file mentions and text media/file attachments while skipping non-text formats and already-scanned prompts", async () => {
    const fake = createFakeLacuna({ supportServe: true })
    const hooks = new Map<string, (ev: any) => Promise<void> | void>()

    mock.module("@opencode/plugin", () => ({
      Plugin: {
        define: (def: any) => def,
      },
      default: {
        defineWindow: (fn: any) => fn,
      },
    }))
    mock.module("@opencode/plugin/rpc", () => ({
      Rpc: {
        define: (spec: any) => spec,
      },
    }))

    let disposePlugin: (() => Promise<void>) | undefined
    try {
      const mod = await import(`../src/index.ts?attachments=${Date.now()}`)
      const pluginDef = mod.default
      disposePlugin = await pluginDef.setup({
        options: { mode: "redact", binaryPath: fake.binPath },
        rpc: {
          register: async () => ({
            events: { emit: async () => {} },
            dispose: async () => {},
          }),
        },
        session: {
          hook: async (name: string, cb: (ev: any) => Promise<void> | void) => {
            hooks.set(name, cb)
            return { dispose: async () => {} }
          },
          interrupt: async () => {},
          synthetic: async () => {},
        },
        tool: {
          hook: async () => ({ dispose: async () => {} }),
        },
        command: {
          transform: async () => ({ dispose: async () => {} }),
        },
      })

      const promptHook = hooks.get("prompt")!
      const contextHook = hooks.get("context")!

      // 1. User types clean prompt mentioning `@.env`
      await promptHook({
        sessionID: "ses-att",
        prompt: {
          text: "Inspect @.env for auth bugs",
          files: [{ uri: "file:///repo/deploy/.env", name: ".env" }],
        },
      })

      // 2. Context hook receives already-scanned prompt text + resolved @.env text + UTF-8 octet-stream dotfile + binary bytes + PNG & PDF
      const pngBytes = new Uint8Array(Buffer.from("hunter2-not-text-png", "utf8"))
      const pdfB64 = Buffer.from("hunter2-not-text-pdf", "utf8").toString("base64")
      const zipBytes = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0x00, 0xff, 0xfe, ...Buffer.from("hunter2")])
      const envB64 = Buffer.from("API_PASS=hunter2\n", "utf8").toString("base64")
      const fileDataUri = `data:application/octet-stream;base64,${Buffer.from("EXTRA_PASS=hunter2", "utf8").toString("base64")}`
      const messages: any[] = [
        {
          role: "user",
          content: [
            { type: "text", text: "Inspect @.env for auth bugs" },
            { type: "text", text: "DB_PASS=hunter2\nPORT=5432\n" },
            {
              type: "media",
              filename: ".env",
              media: { source: { type: "base64", data: envB64, mediaType: "application/octet-stream" } },
            },
            {
              type: "file",
              name: "extra.env",
              mime: "application/octet-stream",
              uri: fileDataUri,
            },
            {
              type: "media",
              filename: "archive.zip",
              media: { source: { type: "bytes", data: zipBytes, mediaType: "application/octet-stream" } },
            },
            {
              type: "media",
              filename: "screen.png",
              media: { source: { type: "bytes", data: pngBytes, mediaType: "image/png" } },
            },
            {
              type: "media",
              filename: "spec.pdf",
              media: { source: { type: "base64", data: pdfB64, mediaType: "application/pdf" } },
            },
          ],
        },
      ]

      await contextHook({ sessionID: "ses-att", messages })

      const parts = messages[0].content
      // Prompt text kept untouched, @.env text redacted in place
      expect(parts[0].text).toBe("Inspect @.env for auth bugs")
      expect(parts[1].text).toBe("DB_PASS=<REDACTED_GENERIC_PASSWORD_SECRET_1>\nPORT=5432\n")
      // UTF-8 dotfile labeled `application/octet-stream` is redacted (no fragile MIME whitelist!)
      expect(Buffer.from(parts[2].media.source.data, "base64").toString("utf8")).toBe(
        "API_PASS=<REDACTED_GENERIC_PASSWORD_SECRET_1>\n",
      )
      // Text file data URI labeled `application/octet-stream` is redacted in place
      expect(parts[3].uri).toContain("data:application/octet-stream;base64,")
      const decodedFileUri = Buffer.from(parts[3].uri.split(",")[1], "base64").toString("utf8")
      expect(decodedFileUri).toBe("EXTRA_PASS=<REDACTED_GENERIC_PASSWORD_SECRET_1>")
      // Actual binary bytes (ZIP), PNG, and PDF are strictly untouched
      expect(parts[4].media.source.data).toBe(zipBytes)
      expect(parts[5].media.source.data).toBe(pngBytes)
      expect(parts[6].media.source.data).toBe(pdfB64)

      // 3. Re-running context hook on the next turn hits SHA-256 clean cache (zero extra scans!)
      const beforeLines = readFileSync(fake.logFile, "utf8").trim().split("\n").length
      await contextHook({ sessionID: "ses-att", messages })
      const afterLines = readFileSync(fake.logFile, "utf8").trim().split("\n").length
      expect(afterLines).toBe(beforeLines)
    } finally {
      if (disposePlugin) await disposePlugin()
      fake.cleanup()
    }
  })

  test("context hook withholds secret-bearing @file attachments cleanly in block mode", async () => {
    const fake = createFakeLacuna({ supportServe: true })
    const guard = new LacunaGuardController({
      mode: "block",
      binaryPath: fake.binPath,
    })

    try {
      guard.recordPromptAttachments("s-blk", [{ uri: "file:///repo/prod/.env", name: "prod/.env" }])
      const messages: any[] = [
        {
          role: "user",
          content: [{ type: "text", text: "DB_PASS=hunter2" }],
        },
      ]
      const changed = await guard.evaluateContextMessages("s-blk", messages)
      expect(changed).toBe(true)
      expect(messages[0].content[0].text).toContain("Lacuna withheld attached file (prod/.env)")
      expect(messages[0].content[0].text).not.toContain("hunter2")
    } finally {
      guard.close()
      fake.cleanup()
    }
  })

  test("MCP tool results with resource.text, structuredContent, serverContent, and text file data URIs are redacted while non-text blocks and metadata are skipped", async () => {
    const fake = createFakeLacuna({ supportServe: true })
    const guard = new LacunaGuardController({
      mode: "redact",
      binaryPath: fake.binPath,
    })

    try {
      // 1. Pure non-text MCP response (image + PDF resource blob + binary file + metadata) -> zero scans
      const binRes = await guard.evaluateToolOutput(
        "s-mcp",
        "mcp__docs__fetch_pdf",
        {},
        {
          content: [
            { type: "image", mimeType: "image/png", data: "hunter2-image-bytes" },
            {
              type: "resource",
              resource: {
                uri: "file:///doc.pdf",
                mimeType: "application/pdf",
                blob: "hunter2-pdf-blob",
              },
            },
            {
              type: "file",
              mime: "application/pdf",
              uri: `data:application/pdf;base64,${Buffer.from("hunter2").toString("base64")}`,
            },
          ],
          metadata: { title: "hunter2-ui-metadata" },
        },
        false,
      )
      expect(binRes.action).toBe("allow")

      // 2. Mixed MCP response with resource.text + structuredContent + serverContent + text file data URI
      const textDataUri = `data:text/plain;base64,${Buffer.from("FILE_PASS=hunter2").toString("base64")}`
      const mcpRes = await guard.evaluateToolOutput(
        "s-mcp",
        "mcp__vault__read",
        {},
        {
          content: [
            { type: "text", text: "Status: OK" },
            {
              type: "resource",
              resource: {
                uri: "file:///repo/.env",
                mimeType: "text/plain",
                text: "RES_PASS=hunter2",
              },
            },
            { type: "file", mime: "text/plain", uri: textDataUri },
            { type: "image", mimeType: "image/png", data: "hunter2-untouched-img" },
          ],
          structuredContent: {
            dbPassword: "hunter2",
            host: "db.internal",
          },
          serverContent: [{ type: "text", text: "SRV_PASS=hunter2" }],
          metadata: { title: "hunter2-metadata-kept" },
        },
        false,
      )

      expect(mcpRes.action).toBe("redact")
      const updated = mcpRes.updatedResult as any
      expect(updated.content[0].text).toBe("Status: OK")
      expect(updated.content[1].resource.text).toBe("RES_PASS=<REDACTED_GENERIC_PASSWORD_SECRET_1>")
      expect(Buffer.from(updated.content[2].uri.split(",")[1], "base64").toString("utf8")).toBe(
        "FILE_PASS=<REDACTED_GENERIC_PASSWORD_SECRET_1>",
      )
      expect(updated.content[3].data).toBe("hunter2-untouched-img")
      expect(updated.structuredContent).toEqual({
        dbPassword: "<REDACTED_GENERIC_PASSWORD_SECRET_1>",
        host: "db.internal",
      })
      expect(updated.serverContent[0].text).toBe("SRV_PASS=<REDACTED_GENERIC_PASSWORD_SECRET_1>")
      expect(updated.metadata).toEqual({ title: "hunter2-metadata-kept" })
    } finally {
      guard.close()
      fake.cleanup()
    }
  })

  test("context hook replays Turn 1 redact/block decisions on Turn 2+ without re-prompting when DB reloads raw @file text", async () => {
    const fake = createFakeLacuna({ supportServe: true })
    const asked: ReviewRequestPayload[] = []
    const decisions: ReviewDecision[] = ["redact", "block"]
    const guard = new LacunaGuardController({
      mode: "ask",
      binaryPath: fake.binPath,
      onReviewRequested: (req) => {
        asked.push(req)
        const d = decisions.shift() ?? "block"
        setTimeout(() => guard.resolveReview(req.requestId, d), 5)
      },
    })

    try {
      guard.registerUi("desktop-1", "desktop")

      // Turn 1: raw @.env + raw notes.txt -> user redacts @.env and withholds notes.txt
      const turn1Messages: any[] = [
        {
          role: "user",
          content: [
            { type: "text", text: "DB_PASS=hunter2\nPORT=5432\n" },
            {
              type: "media",
              filename: "notes.txt",
              media: {
                source: {
                  type: "base64",
                  data: Buffer.from("API_PASS=hunter2\n", "utf8").toString("base64"),
                  mediaType: "text/plain",
                },
              },
            },
          ],
        },
      ]
      expect(await guard.evaluateContextMessages("s-mt", turn1Messages)).toBe(true)
      expect(asked).toHaveLength(2)
      expect(turn1Messages[0].content[0].text).toBe(
        "DB_PASS=<REDACTED_GENERIC_PASSWORD_SECRET_1>\nPORT=5432\n",
      )
      expect(turn1Messages[0].content[1].type).toBe("text")
      expect(turn1Messages[0].content[1].text).toContain("Lacuna withheld attached file (notes.txt)")

      // Turn 2: OpenCode reloads Turn 1's raw unredacted messages from DB alongside Turn 2's clean prompt
      const scansBeforeTurn2 = readFileSync(fake.logFile, "utf8").trim().split("\n").length
      const turn2Messages: any[] = [
        {
          role: "user",
          content: [
            { type: "text", text: "DB_PASS=hunter2\nPORT=5432\n" },
            {
              type: "media",
              filename: "notes.txt",
              media: {
                source: {
                  type: "base64",
                  data: Buffer.from("API_PASS=hunter2\n", "utf8").toString("base64"),
                  mediaType: "text/plain",
                },
              },
            },
          ],
        },
        { role: "assistant", content: [{ type: "text", text: "Done." }] },
        { role: "user", content: [{ type: "text", text: "Now add a unit test." }] },
      ]
      // Mark Turn 2's clean prompt as already scanned by session.hook("prompt")
      await guard.evaluatePrompt("s-mt", "Now add a unit test.")
      const scansAfterPrompt = readFileSync(fake.logFile, "utf8").trim().split("\n").length
      expect(scansAfterPrompt).toBe(scansBeforeTurn2 + 1)

      expect(await guard.evaluateContextMessages("s-mt", turn2Messages)).toBe(true)
      // Zero repeat review dialogs and zero extra scans on Turn 1's attachments!
      expect(asked).toHaveLength(2)
      expect(readFileSync(fake.logFile, "utf8").trim().split("\n").length).toBe(scansAfterPrompt)
      // Turn 1's attachments remain redacted/withheld on the wire!
      expect(turn2Messages[0].content[0].text).toBe(
        "DB_PASS=<REDACTED_GENERIC_PASSWORD_SECRET_1>\nPORT=5432\n",
      )
      expect(turn2Messages[0].content[1].text).toContain("Lacuna withheld attached file (notes.txt)")
      expect(turn2Messages[0].content[1].text).not.toContain("hunter2")
    } finally {
      guard.close()
      fake.cleanup()
    }
  })

  test("live Rust neural model redacts contextual MCP structuredContent and structured output using JSON key names", async () => {
    const rsBin = join(REPO_ROOT, "rust-cli", "target", "release", "lacuna")
    const modelDir = join(REPO_ROOT, "checkpoints", "v12_onnx")
    if (!existsSync(rsBin) || !existsSync(modelDir)) return

    const prevModelDir = process.env.LACUNA_MODEL_DIR
    process.env.LACUNA_MODEL_DIR = modelDir
    const guard = new LacunaGuardController({
      mode: "redact",
      binaryPath: rsBin,
    })

    try {
      // `blue-falcon` is ONLY a secret because of the JSON key `"password"` (twin `"branch": "blue-falcon"` must stay!)
      const res = await guard.evaluateToolOutput(
        "live-mcp",
        "mcp__config__read",
        {},
        {
          content: [{ type: "text", text: "Loaded deployment settings" }],
          structuredContent: {
            branch: "blue-falcon",
            password: "blue-falcon",
          },
          output: {
            branch: "blue-falcon",
            password: "blue-falcon",
          },
        },
        false,
      )
      expect(res.action).toBe("redact")
      const updated = res.updatedResult as any
      expect(updated.structuredContent.branch).toBe("blue-falcon")
      expect(updated.structuredContent.password).toStartWith("<REDACTED_")
      expect(updated.output.branch).toBe("blue-falcon")
      expect(updated.output.password).toStartWith("<REDACTED_")
    } finally {
      guard.close()
      if (prevModelDir === undefined) delete process.env.LACUNA_MODEL_DIR
      else process.env.LACUNA_MODEL_DIR = prevModelDir
    }
  })
})
