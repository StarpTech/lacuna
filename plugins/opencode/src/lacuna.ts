// Pure-neural local Lacuna engine client & guard logic for OpenCode.
// Zero third-party dependencies, zero secret regexes, zero raw secret logging:
// all detection and redaction comes strictly from the local `lacuna` binary
// (keeping a single persistent `lacuna --serve` worker warm in RAM for ~6-15 ms scans,
// with automatic one-shot fallback for older binaries).

import { spawn, spawnSync, type ChildProcessWithoutNullStreams } from "node:child_process"
import { existsSync } from "node:fs"
import { homedir } from "node:os"
import { basename, join } from "node:path"

export const MIN_SCAN_LENGTH = 4
export const MAX_SCAN_CHARS = 150_000
export const MAX_LEAF_SCANS = 24
export const INSTALL_CMD =
  "curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh"

export type GuardMode = "ask" | "redact" | "block"
export type HeadlessAction = "block" | "redact"
export type ReviewDecision = "redact" | "allow" | "block"

export interface AuditFinding {
  label: string
  severity: string
  start: number
  end: number
  confidence: number
  source: string
  encoding: string
  secret_sha256_prefix: string
}

export interface ScanResult {
  action: string
  sanitizedText: string
  findings: AuditFinding[]
  latencyMs: number | null
  warm: boolean
}

export interface GuardStats {
  promptsScanned: number
  toolsScanned: number
  secretsDetected: number
  redacted: number
  blocked: number
  falsePositivesAllowed: number
}

export interface ReviewRequestPayload {
  requestId: string
  sessionID: string
  kind: "prompt" | "tool"
  target: string
  summary: string
  message: string
  hasSpans: boolean
}

export interface GuardStatusPayload {
  enabled: boolean
  mode: GuardMode
  headlessAction: HeadlessAction
  guardToolOutputs: boolean
  binary: string
  engine: string
  interactiveClients: number
  fpAllowlistCount: number
  stats: GuardStats
}

export function cleanMode(value: unknown, fallback: GuardMode = "ask"): GuardMode {
  if (typeof value === "string") {
    const v = value.trim().toLowerCase()
    if (v === "ask" || v === "redact" || v === "block") return v
  }
  return fallback
}

export function cleanHeadlessAction(
  value: unknown,
  fallback: HeadlessAction = "block",
): HeadlessAction {
  if (typeof value === "string") {
    const v = value.trim().toLowerCase()
    if (v === "block" || v === "redact") return v
  }
  return fallback
}

export function resolveLacunaBinary(configuredPath = ""): { bin: string; version: string } | null {
  const candidates: string[] = []
  if (configuredPath.trim()) candidates.push(configuredPath.trim())
  candidates.push("lacuna")

  const home = homedir()
  if (home) {
    candidates.push(join(home, ".local", "bin", "lacuna"))
    candidates.push(join(home, ".cargo", "bin", "lacuna"))
  }
  for (const fallback of ["/opt/homebrew/bin/lacuna", "/usr/local/bin/lacuna"]) {
    if (!candidates.includes(fallback)) candidates.push(fallback)
  }

  for (const bin of candidates) {
    if (bin.includes("/") && !existsSync(bin)) continue
    try {
      const res = spawnSync(bin, ["--version"], {
        encoding: "utf8",
        timeout: 5000,
        stdio: ["ignore", "pipe", "pipe"],
      })
      if (res.status === 0) {
        const version = (res.stdout || res.stderr || "").trim() || "lacuna"
        return { bin, version }
      }
    } catch {
      // Try next candidate
    }
  }
  return null
}

/**
 * Persistent warm `lacuna --serve` worker over private stdio pipes (~6-15 ms per scan),
 * with serialized concurrency, single-retry crash respawn, and automatic one-shot fallback.
 */
export class WarmLacunaClient {
  private configuredBinary: string
  binPath: string | null = null
  binVersion = ""
  serveSupported = true
  warmScans = 0
  coldScans = 0
  lastLatencyMs: number | null = null

  private proc: ChildProcessWithoutNullStreams | null = null
  private stdoutBuf = ""
  private lineWaiters: Array<(line: string | null) => void> = []
  private bufferedLines: string[] = []
  private exited = false
  private nextId = 1
  private lock: Promise<void> = Promise.resolve()

  constructor(configuredBinary = "") {
    this.configuredBinary = configuredBinary
  }

  ensureBinary(): string | null {
    if (this.binPath) return this.binPath
    const found = resolveLacunaBinary(this.configuredBinary)
    if (found) {
      this.binPath = found.bin
      this.binVersion = found.version
      return this.binPath
    }
    return null
  }

  prewarm(): void {
    void this.withLock(async () => {
      const bin = this.ensureBinary()
      if (bin && this.serveSupported && !this.proc) {
        await this.startServeLocked(bin)
      }
    }).catch(() => {
      // Errors handled lazily on scan
    })
  }

  private async withLock<T>(fn: () => Promise<T>): Promise<T> {
    let release!: () => void
    const prev = this.lock
    this.lock = new Promise<void>((resolve) => {
      release = resolve
    })
    await prev
    try {
      return await fn()
    } finally {
      release()
    }
  }

  private pushLine(line: string | null): void {
    if (this.lineWaiters.length > 0) {
      const waiter = this.lineWaiters.shift()!
      waiter(line)
    } else if (line !== null) {
      this.bufferedLines.push(line)
    }
  }

  private readLine(timeoutMs = 25_000): Promise<string | null> {
    if (this.bufferedLines.length > 0) {
      return Promise.resolve(this.bufferedLines.shift()!)
    }
    if (this.exited || !this.proc) {
      return Promise.resolve(null)
    }
    return new Promise<string | null>((resolve) => {
      let settled = false
      const timer = setTimeout(() => {
        if (settled) return
        settled = true
        const idx = this.lineWaiters.indexOf(onLine)
        if (idx >= 0) this.lineWaiters.splice(idx, 1)
        resolve(null)
      }, timeoutMs)

      const onLine = (line: string | null) => {
        if (settled) return
        settled = true
        clearTimeout(timer)
        resolve(line)
      }
      this.lineWaiters.push(onLine)
    })
  }

  private closeProcLocked(): void {
    const child = this.proc
    this.proc = null
    this.exited = true
    this.stdoutBuf = ""
    this.bufferedLines = []
    while (this.lineWaiters.length > 0) {
      this.lineWaiters.shift()!(null)
    }
    if (!child) return
    try {
      child.stdin.end()
    } catch {
      // ignore
    }
    try {
      if (child.exitCode === null && !child.killed) {
        child.kill("SIGTERM")
      }
    } catch {
      // ignore
    }
  }

  private async startServeLocked(bin: string): Promise<boolean> {
    if (this.proc && !this.exited) return true
    this.closeProcLocked()

    let child: ChildProcessWithoutNullStreams
    try {
      child = spawn(bin, ["--serve"], {
        stdio: ["pipe", "pipe", "ignore"],
      })
    } catch {
      this.serveSupported = false
      return false
    }

    this.proc = child
    this.exited = false
    this.stdoutBuf = ""
    this.bufferedLines = []

    child.stdout.setEncoding("utf8")
    child.stdout.on("data", (chunk: string) => {
      this.stdoutBuf += chunk
      let nl = this.stdoutBuf.indexOf("\n")
      while (nl !== -1) {
        const line = this.stdoutBuf.slice(0, nl).trim()
        this.stdoutBuf = this.stdoutBuf.slice(nl + 1)
        if (line.length > 0) this.pushLine(line)
        nl = this.stdoutBuf.indexOf("\n")
      }
    })
    const onEnd = () => {
      if (this.proc === child) {
        this.exited = true
        while (this.lineWaiters.length > 0) {
          this.lineWaiters.shift()!(null)
        }
      }
    }
    child.on("exit", onEnd)
    child.on("error", onEnd)

    const readyLine = await this.readLine(20_000)
    if (!readyLine) {
      this.closeProcLocked()
      this.serveSupported = false
      return false
    }
    try {
      const handshake = JSON.parse(readyLine)
      if (!handshake || handshake.ready !== true) {
        this.closeProcLocked()
        this.serveSupported = false
        return false
      }
    } catch {
      this.closeProcLocked()
      this.serveSupported = false
      return false
    }
    return true
  }

  private normalize(parsed: Record<string, unknown>, originalText: string, warm: boolean): ScanResult {
    const findings = Array.isArray(parsed.findings) ? (parsed.findings as AuditFinding[]) : []
    const sanitized =
      typeof parsed.sanitized_text === "string" ? parsed.sanitized_text : originalText
    const finalSanitized =
      originalText.length > MAX_SCAN_CHARS
        ? sanitized + originalText.slice(MAX_SCAN_CHARS)
        : sanitized
    const latencyMs = typeof parsed.latency_ms === "number" ? parsed.latency_ms : null
    if (latencyMs !== null) this.lastLatencyMs = latencyMs
    return {
      action: typeof parsed.action === "string" ? parsed.action : "allow",
      sanitizedText: finalSanitized,
      findings,
      latencyMs,
      warm,
    }
  }

  async scan(text: string): Promise<ScanResult | null> {
    const payload = text.length > MAX_SCAN_CHARS ? text.slice(0, MAX_SCAN_CHARS) : text
    return this.withLock(async () => {
      const bin = this.ensureBinary()
      if (!bin) return null

      if (this.serveSupported) {
        for (let attempt = 0; attempt < 2; attempt += 1) {
          if (!this.proc || this.exited) {
            const started = await this.startServeLocked(bin)
            if (!started) break
          }
          const reqId = this.nextId
          this.nextId += 1
          try {
            const reqLine = JSON.stringify({ id: reqId, text: payload, mode: "redact" }) + "\n"
            await new Promise<void>((resolve, reject) => {
              if (!this.proc || this.exited) {
                reject(new Error("warm worker closed"))
                return
              }
              this.proc.stdin.write(reqLine, "utf8", (err) => (err ? reject(err) : resolve()))
            })
            const respLine = await this.readLine(25_000)
            if (!respLine) {
              this.closeProcLocked()
              if (attempt === 0) continue
              throw new Error("lacuna warm worker exited unexpectedly")
            }
            const parsed = JSON.parse(respLine) as Record<string, unknown>
            if (typeof parsed.error === "string") {
              throw new Error("lacuna worker error: " + parsed.error)
            }
            this.warmScans += 1
            return this.normalize(parsed, text, true)
          } catch (err) {
            this.closeProcLocked()
            if (attempt === 0 && this.serveSupported) continue
            throw err
          }
        }
      }

      // One-shot fallback for older `lacuna` binaries without `--serve`
      const res = spawnSync(bin, ["--redact", "--json"], {
        input: payload,
        encoding: "utf8",
        timeout: 25_000,
        maxBuffer: 16 * 1024 * 1024,
      })
      if (res.status !== 0 && !res.stdout) {
        throw new Error(`lacuna exited with code ${res.status}: ${(res.stderr || "").trim()}`)
      }
      const parsed = JSON.parse(res.stdout) as Record<string, unknown>
      this.coldScans += 1
      return this.normalize(parsed, text, false)
    })
  }

  engineStatus(): string {
    const last = this.lastLatencyMs !== null ? `, last ${this.lastLatencyMs.toFixed(1)} ms` : ""
    if (!this.serveSupported) {
      return `one-shot fallback (${this.coldScans} scan(s)${last}; upgrade lacuna for --serve)`
    }
    if (this.proc && !this.exited) {
      const pidPart = typeof this.proc.pid === "number" ? `pid ${this.proc.pid}, ` : ""
      return `warm worker ready (${pidPart}${this.warmScans} scan(s)${last})`
    }
    return "warm worker (starts on first scan)"
  }

  close(): void {
    this.closeProcLocked()
  }
}

export function filterSessionAllowed(
  scan: ScanResult,
  allowedHashes: Set<string>,
): { activeFindings: AuditFinding[]; shouldAct: boolean } {
  if (scan.action === "allow") return { activeFindings: [], shouldAct: false }
  if (scan.findings.length === 0) return { activeFindings: [], shouldAct: true }
  const activeFindings = scan.findings.filter((f) => {
    const h = typeof f.secret_sha256_prefix === "string" ? f.secret_sha256_prefix : ""
    return !h || !allowedHashes.has(h)
  })
  return { activeFindings, shouldAct: activeFindings.length > 0 }
}

export function rememberAllowedFindings(
  findings: AuditFinding[],
  allowedHashes: Set<string>,
): number {
  let added = 0
  for (const f of findings) {
    const h = typeof f.secret_sha256_prefix === "string" ? f.secret_sha256_prefix : ""
    if (h && !allowedHashes.has(h)) {
      allowedHashes.add(h)
      added += 1
    }
  }
  return added
}

export function summarizeFindings(findings: AuditFinding[]): string {
  if (!findings || findings.length === 0) return "suspected secret"
  const labels: string[] = []
  const hashes: string[] = []
  for (const f of findings) {
    const lbl = f.label || "SECRET"
    if (!labels.includes(lbl)) labels.push(lbl)
    const h = (f.secret_sha256_prefix || "").slice(0, 8)
    if (h && !hashes.includes(h)) hashes.push(h)
  }
  const labelStr =
    labels.slice(0, 3).join(", ") + (labels.length > 3 ? ` +${labels.length - 3}` : "")
  const hashStr = hashes.length > 0 ? ` · sha256:${hashes.slice(0, 2).join(",")}` : ""
  return `${labelStr}${hashStr}`
}

export function formatFindingPreviews(
  text: string,
  allFindings: AuditFinding[],
  activeFindings: AuditFinding[],
): string {
  if (!text || !Array.isArray(activeFindings) || activeFindings.length === 0) return ""
  const chars = Array.from(text)
  const validAll = (Array.isArray(allFindings) ? allFindings : activeFindings)
    .filter(
      (f) => f && typeof f.start === "number" && typeof f.end === "number" && f.start >= 0 && f.end > f.start,
    )
    .slice()
    .sort((a, b) => a.start - b.start)

  const lines: string[] = []
  for (const f of activeFindings.slice(0, 3)) {
    if (typeof f.start !== "number" || typeof f.end !== "number" || f.start < 0 || f.end <= f.start) {
      continue
    }
    const start = Math.min(f.start, chars.length)
    let lineNo = 1
    let lineStart = 0
    for (let i = 0; i < start; i += 1) {
      if (chars[i] === "\n") {
        lineNo += 1
        lineStart = i + 1
      }
    }
    let lineEnd = chars.length
    for (let i = start; i < chars.length; i += 1) {
      if (chars[i] === "\n") {
        lineEnd = i
        break
      }
    }

    let masked = ""
    let cursor = lineStart
    let focusPos = -1
    for (const other of validAll) {
      const os = Math.max(other.start, lineStart)
      const oe = Math.min(other.end, lineEnd)
      if (oe <= lineStart || os >= lineEnd || os >= oe) continue
      if (os > cursor) masked += chars.slice(cursor, os).join("")
      if (other.start === f.start && focusPos === -1) focusPos = masked.length
      masked += `<REDACTED_${other.label || "SECRET"}>`
      cursor = Math.max(cursor, oe)
    }
    if (cursor < lineEnd) masked += chars.slice(cursor, lineEnd).join("")

    const clean = masked.replace(/[\r\t]+/g, " ").trim()
    let snippet = clean
    if (clean.length > 96) {
      const center = focusPos >= 0 ? focusPos : 0
      const winStart = Math.max(0, center - 32)
      const winEnd = Math.min(clean.length, winStart + 96)
      snippet =
        (winStart > 0 ? "…" : "") +
        clean.slice(winStart, winEnd).trim() +
        (winEnd < clean.length ? "…" : "")
    }

    const lbl = f.label || "SECRET"
    const h = (f.secret_sha256_prefix || "").slice(0, 8)
    const tag = h ? `${lbl} · sha256:${h}` : lbl
    lines.push(`• Line ${lineNo} [${tag}]: ${snippet}`)
  }
  if (activeFindings.length > 3) {
    lines.push(`• (+${activeFindings.length - 3} more finding(s))`)
  }
  return lines.join("\n")
}

export function buildReviewMessage(
  target: string,
  findings: AuditFinding[],
  text = "",
  allFindings: AuditFinding[] = findings,
): string {
  const n = findings.length
  const noun = n === 1 ? "1 secret" : n > 1 ? `${n} secrets` : "a suspected secret"
  const summary = summarizeFindings(findings)
  const previews = formatFindingPreviews(text, allFindings, findings)
  if (previews) {
    return `Lacuna detected ${noun} in ${target} before sending to the model:\n${previews}\nHow would you like to proceed?`
  }
  return `Lacuna detected ${noun} in ${target} (${summary}) before sending to the model. How would you like to proceed?`
}

export function describeToolTarget(toolName: string, input: unknown): string {
  const name = toolName || "tool"
  if (input && typeof input === "object") {
    const rec = input as Record<string, unknown>
    for (const key of ["filePath", "file_path", "path", "file"]) {
      const val = rec[key]
      if (typeof val === "string" && val.trim()) {
        return `${name} (${basename(val)}) output`
      }
    }
  }
  return `${name} output`
}

export function extractToolResultText(result: unknown): string {
  if (!result) return ""
  if (typeof result === "string") return result
  if (typeof result !== "object") return ""
  const rec = result as Record<string, unknown>
  const parts: string[] = []
  if (typeof rec.content === "string") {
    parts.push(rec.content)
  } else if (Array.isArray(rec.content)) {
    for (const item of rec.content) {
      if (item && typeof item === "object" && (item as Record<string, unknown>).type === "text") {
        const t = (item as Record<string, unknown>).text
        if (typeof t === "string") parts.push(t)
      }
    }
  }
  if (parts.length > 0) return parts.join("\n")
  if (typeof rec.output === "string") return rec.output
  if (rec.output !== undefined) {
    collectStrings(rec.output, parts, 0)
    return parts.join("\n")
  }
  return ""
}

function collectStrings(val: unknown, acc: string[], depth: number): void {
  if (depth > 8 || acc.length >= 64 || val == null) return
  if (typeof val === "string") {
    if (val.trim().length >= MIN_SCAN_LENGTH) acc.push(val)
    return
  }
  if (Array.isArray(val)) {
    for (const item of val) collectStrings(item, acc, depth + 1)
    return
  }
  if (typeof val === "object") {
    for (const v of Object.values(val as Record<string, unknown>)) {
      collectStrings(v, acc, depth + 1)
    }
  }
}

export async function redactStructuredValue(
  client: WarmLacunaClient,
  value: unknown,
  initialScan: ScanResult,
  initialText: string,
  allowedHashes: Set<string>,
  budget: { remaining: number; changed: boolean },
  depth = 0,
): Promise<unknown> {
  if (depth > 8 || value == null) return value
  if (typeof value === "string") {
    if (value.trim().length < MIN_SCAN_LENGTH) return value
    if (value === initialText) {
      if (initialScan.sanitizedText !== value) {
        budget.changed = true
        return initialScan.sanitizedText
      }
      return value
    }
    if (budget.remaining <= 0) return value
    budget.remaining -= 1
    const s = await client.scan(value)
    if (s) {
      const { shouldAct } = filterSessionAllowed(s, allowedHashes)
      if (shouldAct && s.sanitizedText !== value) {
        budget.changed = true
        return s.sanitizedText
      }
    }
    return value
  }
  if (Array.isArray(value)) {
    const out: unknown[] = []
    for (const item of value) {
      out.push(
        await redactStructuredValue(
          client,
          item,
          initialScan,
          initialText,
          allowedHashes,
          budget,
          depth + 1,
        ),
      )
    }
    return out
  }
  if (typeof value === "object") {
    const copy: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      copy[k] = await redactStructuredValue(
        client,
        v,
        initialScan,
        initialText,
        allowedHashes,
        budget,
        depth + 1,
      )
    }
    return copy
  }
  return value
}

export interface LacunaGuardOptions {
  mode?: unknown
  headlessAction?: unknown
  headless_action?: unknown
  guardToolOutputs?: unknown
  guard_tool_outputs?: unknown
  binaryPath?: unknown
  binary_path?: unknown
  onReviewRequested?: (req: ReviewRequestPayload) => void | Promise<void>
  onStatusChanged?: (status: GuardStatusPayload) => void | Promise<void>
}

/**
 * Stateful, session-scoped Lacuna pre-inference guard controller used by the
 * OpenCode V2 server plugin, RPC handlers, and V1 compatibility adapter.
 */
export class LacunaGuardController {
  enabled = true
  mode: GuardMode
  headlessAction: HeadlessAction
  guardToolOutputs: boolean
  readonly client: WarmLacunaClient

  private readonly allowedBySession = new Map<string, Set<string>>()
  private readonly uiClients = new Map<string, { surface: string; seenAt: number }>()
  private readonly pendingReviews = new Map<
    string,
    { payload: ReviewRequestPayload; resolve: (decision: ReviewDecision) => void }
  >()
  private nextReviewId = 1
  private readonly onReviewRequested?: (req: ReviewRequestPayload) => void | Promise<void>
  private readonly onStatusChanged?: (status: GuardStatusPayload) => void | Promise<void>

  readonly stats: GuardStats = {
    promptsScanned: 0,
    toolsScanned: 0,
    secretsDetected: 0,
    redacted: 0,
    blocked: 0,
    falsePositivesAllowed: 0,
  }

  constructor(opts: LacunaGuardOptions = {}) {
    this.mode = cleanMode(opts.mode ?? process.env.LACUNA_OPENCODE_MODE, "ask")
    this.headlessAction = cleanHeadlessAction(
      opts.headlessAction ?? opts.headless_action ?? process.env.LACUNA_OPENCODE_HEADLESS_ACTION,
      "block",
    )
    const gto = opts.guardToolOutputs ?? opts.guard_tool_outputs
    this.guardToolOutputs = typeof gto === "boolean" ? gto : true
    const binPath =
      typeof opts.binaryPath === "string"
        ? opts.binaryPath
        : typeof opts.binary_path === "string"
          ? opts.binary_path
          : process.env.LACUNA_BINARY_PATH || ""
    this.client = new WarmLacunaClient(binPath)
    this.onReviewRequested = opts.onReviewRequested
    this.onStatusChanged = opts.onStatusChanged
  }

  private sessionAllowlist(sessionID: string): Set<string> {
    const key = sessionID || "default"
    let set = this.allowedBySession.get(key)
    if (!set) {
      set = new Set<string>()
      this.allowedBySession.set(key, set)
    }
    return set
  }

  registerUi(clientId: string, surface: string): GuardStatusPayload {
    this.uiClients.set(clientId, { surface, seenAt: Date.now() })
    return this.getStatus()
  }

  unregisterUi(clientId: string): void {
    this.uiClients.delete(clientId)
  }

  hasInteractiveUi(): boolean {
    return this.uiClients.size > 0
  }

  listPendingReviews(): ReviewRequestPayload[] {
    return [...this.pendingReviews.values()].map((p) => p.payload)
  }

  resolveReview(requestId: string, decision: ReviewDecision): boolean {
    const entry = this.pendingReviews.get(requestId)
    if (!entry) return false
    this.pendingReviews.delete(requestId)
    entry.resolve(decision)
    return true
  }

  private async askInteractiveUi(payload: ReviewRequestPayload): Promise<ReviewDecision> {
    if (!this.hasInteractiveUi() || !this.onReviewRequested) {
      return this.headlessAction
    }
    const decisionPromise = new Promise<ReviewDecision>((resolve) => {
      this.pendingReviews.set(payload.requestId, { payload, resolve })
    })
    try {
      await this.onReviewRequested(payload)
    } catch {
      this.pendingReviews.delete(payload.requestId)
      return "block"
    }
    return decisionPromise
  }

  private emitStatus(): void {
    if (this.onStatusChanged) {
      void Promise.resolve(this.onStatusChanged(this.getStatus())).catch(() => {})
    }
  }

  getStatus(): GuardStatusPayload {
    const bin = this.client.ensureBinary()
    let fpCount = 0
    for (const s of this.allowedBySession.values()) fpCount += s.size
    return {
      enabled: this.enabled,
      mode: this.mode,
      headlessAction: this.headlessAction,
      guardToolOutputs: this.guardToolOutputs,
      binary: bin ? `${this.client.binVersion} (${bin})` : `NOT FOUND — install via: ${INSTALL_CMD}`,
      engine: this.client.engineStatus(),
      interactiveClients: this.uiClients.size,
      fpAllowlistCount: fpCount,
      stats: { ...this.stats },
    }
  }

  formatStatusText(): string {
    const s = this.getStatus()
    return [
      `Lacuna pre-inference guard (OpenCode): ${s.enabled ? "enabled" : "paused"}`,
      `  Mode: ${s.mode} (headless fallback: ${s.headlessAction})`,
      `  Interactive UI clients: ${s.interactiveClients}`,
      `  Tool outputs guarded: ${s.guardToolOutputs ? "yes" : "no"}`,
      `  Binary: ${s.binary}`,
      `  Engine: ${s.engine}`,
      `  Session stats: ${s.stats.promptsScanned} prompts, ${s.stats.toolsScanned} tools scanned · ${s.stats.secretsDetected} detected (${s.stats.redacted} redacted, ${s.stats.blocked} withheld, ${s.stats.falsePositivesAllowed} FP allowed)`,
      `  Session FP allowlist: ${s.fpAllowlistCount} sha256 hash(es)`,
    ].join("\n")
  }

  configure(patch: {
    enabled?: boolean
    mode?: string
    headlessAction?: string
    guardToolOutputs?: boolean
    resetFalsePositives?: boolean
  }): GuardStatusPayload {
    if (typeof patch.enabled === "boolean") this.enabled = patch.enabled
    if (typeof patch.mode === "string") this.mode = cleanMode(patch.mode, this.mode)
    if (typeof patch.headlessAction === "string") {
      this.headlessAction = cleanHeadlessAction(patch.headlessAction, this.headlessAction)
    }
    if (typeof patch.guardToolOutputs === "boolean") {
      this.guardToolOutputs = patch.guardToolOutputs
    }
    if (patch.resetFalsePositives === true) {
      this.allowedBySession.clear()
    }
    this.emitStatus()
    return this.getStatus()
  }

  /**
   * Inspect a user prompt text before inference.
   * Returns `{ action: "allow" | "redact" | "block", text, summary, reason? }`.
   */
  async evaluatePrompt(
    sessionID: string,
    text: string,
  ): Promise<{ action: ReviewDecision; text: string; summary: string; reason?: string }> {
    if (!this.enabled || text.trim().length < MIN_SCAN_LENGTH) {
      return { action: "allow", text, summary: "" }
    }
    const scan = await this.client.scan(text)
    if (!scan) {
      return { action: "allow", text, summary: "" }
    }
    this.stats.promptsScanned += 1
    const allowlist = this.sessionAllowlist(sessionID)
    const { activeFindings, shouldAct } = filterSessionAllowed(scan, allowlist)
    if (!shouldAct) {
      this.emitStatus()
      return { action: "allow", text, summary: "" }
    }

    this.stats.secretsDetected += Math.max(1, activeFindings.length)
    const summary = summarizeFindings(activeFindings)
    const hasSpans = scan.sanitizedText !== text

    let decision: ReviewDecision = this.mode === "ask" ? this.headlessAction : this.mode
    if (this.mode === "ask" && this.hasInteractiveUi()) {
      const requestId = `lacuna-req-${this.nextReviewId++}`
      decision = await this.askInteractiveUi({
        requestId,
        sessionID,
        kind: "prompt",
        target: "your prompt",
        summary,
        message: buildReviewMessage("your prompt", activeFindings, text, scan.findings),
        hasSpans,
      })
    }

    if (decision === "allow") {
      rememberAllowedFindings(activeFindings, allowlist)
      this.stats.falsePositivesAllowed += 1
      this.emitStatus()
      return { action: "allow", text, summary }
    }

    if (decision === "redact" && hasSpans) {
      this.stats.redacted += 1
      this.emitStatus()
      return { action: "redact", text: scan.sanitizedText, summary }
    }

    this.stats.blocked += 1
    this.emitStatus()
    const previews = formatFindingPreviews(text, scan.findings, activeFindings)
    const detail = previews ? `\n${previews}\n` : " "
    return {
      action: "block",
      text,
      summary,
      reason: `Lacuna blocked your prompt before inference (${summary}).${detail}Edit the prompt or switch mode via /lacuna.`,
    }
  }

  /**
   * Inspect a tool output (completed or errored) before it reaches the LLM.
   */
  async evaluateToolOutput(
    sessionID: string,
    toolName: string,
    input: unknown,
    result: unknown,
    isError = false,
  ): Promise<{
    action: ReviewDecision
    summary: string
    updatedResult?: unknown
    withholdMessage?: string
  }> {
    if (!this.enabled || !this.guardToolOutputs) {
      return { action: "allow", summary: "" }
    }
    const outputText = extractToolResultText(result)
    if (outputText.trim().length < MIN_SCAN_LENGTH) {
      return { action: "allow", summary: "" }
    }
    const scan = await this.client.scan(outputText)
    if (!scan) {
      return { action: "allow", summary: "" }
    }
    this.stats.toolsScanned += 1
    const allowlist = this.sessionAllowlist(sessionID)
    const { activeFindings, shouldAct } = filterSessionAllowed(scan, allowlist)
    if (!shouldAct) {
      this.emitStatus()
      return { action: "allow", summary: "" }
    }

    this.stats.secretsDetected += Math.max(1, activeFindings.length)
    const summary = summarizeFindings(activeFindings)
    const target = describeToolTarget(toolName, input)
    const hasSpans = scan.sanitizedText !== outputText

    let decision: ReviewDecision = this.mode === "ask" ? this.headlessAction : this.mode
    if (this.mode === "ask" && this.hasInteractiveUi()) {
      const requestId = `lacuna-req-${this.nextReviewId++}`
      decision = await this.askInteractiveUi({
        requestId,
        sessionID,
        kind: "tool",
        target,
        summary,
        message: buildReviewMessage(target, activeFindings, outputText, scan.findings),
        hasSpans,
      })
    }

    if (decision === "allow") {
      rememberAllowedFindings(activeFindings, allowlist)
      this.stats.falsePositivesAllowed += 1
      this.emitStatus()
      return { action: "allow", summary }
    }

    if (decision === "redact" && hasSpans) {
      if (isError || typeof result === "string") {
        this.stats.redacted += 1
        this.emitStatus()
        return { action: "redact", summary, updatedResult: scan.sanitizedText }
      }
      const budget = { remaining: MAX_LEAF_SCANS, changed: false }
      const redacted = await redactStructuredValue(
        this.client,
        result,
        scan,
        outputText,
        allowlist,
        budget,
        0,
      )
      if (budget.changed) {
        this.stats.redacted += 1
        this.emitStatus()
        return { action: "redact", summary, updatedResult: redacted }
      }
    }

    this.stats.blocked += 1
    this.emitStatus()
    const previews = formatFindingPreviews(outputText, scan.findings, activeFindings)
    const detail = previews ? `\n${previews}` : ""
    return {
      action: "block",
      summary,
      withholdMessage: `Lacuna withheld ${target} before inference because it contained a detected secret (${summary}).${detail}`,
    }
  }

  close(): void {
    for (const entry of this.pendingReviews.values()) {
      entry.resolve("block")
    }
    this.pendingReviews.clear()
    this.client.close()
  }
}
