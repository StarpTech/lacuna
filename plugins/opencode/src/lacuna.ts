// Pure-neural local Lacuna engine client & guard logic for OpenCode.
// Zero third-party dependencies, zero secret regexes, zero raw secret logging:
// all detection and redaction comes strictly from the local `lacuna` binary
// (keeping a single persistent `lacuna --serve` worker warm in RAM for ~6-15 ms scans).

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

export interface ReviewFindingPreview {
  label: string
  severity: string
  line?: number
  charLength: number
  snippet: string
  afterHint?: string
}

export interface ReviewRequestPayload {
  requestId: string
  sessionID: string
  kind: "prompt" | "tool"
  target: string
  summary: string
  message: string
  hasSpans: boolean
  findings?: ReviewFindingPreview[]
  totalFindings?: number
}

export interface GuardStatusPayload {
  enabled: boolean
  mode: GuardMode
  headlessAction: HeadlessAction
  guardToolOutputs: boolean
  binary: string
  engine: string
  engineError?: string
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
 * with serialized concurrency and single-retry crash respawn.
 */
export class WarmLacunaClient {
  private configuredBinary: string
  binPath: string | null = null
  binVersion = ""
  warmScans = 0
  lastLatencyMs: number | null = null
  lastError = ""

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

  prewarm(): Promise<void> {
    return this.withLock(async () => {
      const bin = this.ensureBinary()
      if (bin && !this.proc) {
        await this.startServeLocked(bin)
      }
    }).catch(() => {
      // Handshake error recorded in this.lastError and surfaced via getStatus()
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

  private async startServeLocked(bin: string): Promise<void> {
    if (this.proc && !this.exited) return
    this.closeProcLocked()

    const child = spawn(bin, ["--serve"], {
      stdio: ["pipe", "pipe", "ignore"],
    })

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
    let handshake: Record<string, unknown> | null = null
    if (readyLine) {
      try {
        handshake = JSON.parse(readyLine) as Record<string, unknown>
      } catch {
        handshake = null
      }
    }
    if (!handshake || handshake.ready !== true) {
      this.closeProcLocked()
      const ver = this.binVersion ? ` (${this.binVersion})` : ""
      this.binPath = null
      const msg = `lacuna --serve handshake failed${ver} — requires lacuna >= 1.3.0; install via: ${INSTALL_CMD}`
      this.lastError = msg
      throw new Error(msg)
    }
    this.lastError = ""
  }

  private normalize(parsed: Record<string, unknown>, originalText: string): ScanResult {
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
      warm: true,
    }
  }

  async scan(
    text: string,
    countStat = true,
    mode: "redact" | "block" = "redact",
    context?: string,
  ): Promise<ScanResult | null> {
    const payload = text.length > MAX_SCAN_CHARS ? text.slice(0, MAX_SCAN_CHARS) : text
    const scanMode = mode === "block" ? "block" : "redact"
    return this.withLock(async () => {
      const bin = this.ensureBinary()
      if (!bin) return null

      for (let attempt = 0; attempt < 2; attempt += 1) {
        if (!this.proc || this.exited) {
          await this.startServeLocked(bin)
        }
        const reqId = this.nextId
        this.nextId += 1
        try {
          const reqObj: Record<string, unknown> = { id: reqId, text: payload, mode: scanMode }
          if (context) reqObj.context = context
          const reqLine = JSON.stringify(reqObj) + "\n"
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
          if (countStat) this.warmScans += 1
          return this.normalize(parsed, text)
        } catch (err) {
          this.closeProcLocked()
          if (attempt === 0) continue
          throw err
        }
      }
      throw new Error("lacuna warm worker unavailable")
    })
  }

  engineStatus(): string {
    if (this.lastError) {
      return `unavailable (${this.lastError})`
    }
    const last = this.lastLatencyMs !== null ? `, last ${this.lastLatencyMs.toFixed(1)} ms` : ""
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

export function formatLabel(raw: string | undefined): string {
  if (!raw || !raw.trim()) return "secret"
  return raw.trim().toLowerCase().replace(/_/g, " ")
}

export function summarizeFindings(findings: AuditFinding[]): string {
  if (!findings || findings.length === 0) return "suspected secret"
  const labels: string[] = []
  for (const f of findings) {
    const lbl = formatLabel(f.label)
    if (!labels.includes(lbl)) labels.push(lbl)
  }
  return labels.slice(0, 3).join(", ") + (labels.length > 3 ? ` +${labels.length - 3}` : "")
}

function stripReadGutter(
  s: string,
  allowColonGutter = false,
): { text: string; gutterLine: number | null; strippedChars: number } {
  const re = allowColonGutter
    ? /^\s*(\d+)(?:→|\|\s|:\s|\t)(.*)$/
    : /^\s*(\d+)(?:→|\|\s|\t)(.*)$/
  const m = s.match(re)
  if (!m) return { text: s, gutterLine: null, strippedChars: 0 }
  const line = Number.parseInt(m[1], 10)
  return {
    text: m[2],
    gutterLine: Number.isFinite(line) && line >= 1 ? line : null,
    strippedChars: s.length - m[2].length,
  }
}

function maskLineSlice(
  chars: string[],
  lineStart: number,
  lineEnd: number,
  validAll: AuditFinding[],
  focusStart: number | null,
  allowColonGutter = false,
): { clean: string; gutterLine: number | null; focusPos: number } {
  let masked = ""
  let cursor = lineStart
  let focusPos = -1
  for (const other of validAll) {
    const os = Math.max(other.start, lineStart)
    const oe = Math.min(other.end, lineEnd)
    if (oe <= lineStart || os >= lineEnd || os >= oe) continue
    if (os > cursor) masked += chars.slice(cursor, os).join("")
    if (focusStart !== null && other.start === focusStart && focusPos === -1) {
      focusPos = masked.length
    }
    masked += "<REDACTED>"
    cursor = Math.max(cursor, oe)
  }
  if (cursor < lineEnd) masked += chars.slice(cursor, lineEnd).join("")
  const { text: withoutGutter, gutterLine, strippedChars } = stripReadGutter(
    masked,
    allowColonGutter,
  )
  const adjFocus = focusPos >= 0 ? Math.max(0, focusPos - strippedChars) : -1
  const clean = withoutGutter.replace(/[\r\t]+/g, " ").trim()
  return { clean, gutterLine, focusPos: adjFocus }
}

export function buildFindingPreviews(
  text: string,
  allFindings: AuditFinding[],
  activeFindings: AuditFinding[],
  opts: { baseLine?: number; alwaysShowLine?: boolean; maxItems?: number } = {},
): ReviewFindingPreview[] {
  if (!text || !Array.isArray(activeFindings) || activeFindings.length === 0) return []
  const chars = Array.from(text)
  const validAll = (Array.isArray(allFindings) ? allFindings : activeFindings)
    .filter(
      (f) => f && typeof f.start === "number" && typeof f.end === "number" && f.start >= 0 && f.end > f.start,
    )
    .slice()
    .sort((a, b) => a.start - b.start)

  const baseLine = typeof opts.baseLine === "number" && opts.baseLine >= 1 ? Math.floor(opts.baseLine) : 1
  const showLine = Boolean(opts.alwaysShowLine) || text.includes("\n") || baseLine > 1
  const allowColonGutter = Boolean(opts.alwaysShowLine) || /^Read file .*, lines \d+/i.test(text)
  const maxItems = typeof opts.maxItems === "number" && opts.maxItems >= 1 ? opts.maxItems : 5

  const items: ReviewFindingPreview[] = []
  for (const f of activeFindings.slice(0, maxItems)) {
    if (typeof f.start !== "number" || typeof f.end !== "number" || f.start < 0 || f.end <= f.start) {
      continue
    }
    const start = Math.min(f.start, chars.length)
    let relLine = 0
    let lineStart = 0
    for (let i = 0; i < start; i += 1) {
      if (chars[i] === "\n") {
        relLine += 1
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

    const { clean, gutterLine, focusPos } = maskLineSlice(
      chars,
      lineStart,
      lineEnd,
      validAll,
      f.start,
      allowColonGutter,
    )
    let snippet = clean
    if (clean.length > 84) {
      const center = focusPos >= 0 ? focusPos : 0
      const winStart = Math.max(0, center - 28)
      const winEnd = Math.min(clean.length, winStart + 84)
      snippet =
        (winStart > 0 ? "…" : "") +
        clean.slice(winStart, winEnd).trim() +
        (winEnd < clean.length ? "…" : "")
    }

    const nonSecret = clean.replace(/<REDACTED>/g, "").replace(/[^a-zA-Z0-9]/g, "")
    let afterHint: string | undefined
    if (nonSecret.length < 6 && lineStart > 0) {
      let scanEnd = lineStart - 1
      for (let lookback = 0; lookback < 2 && scanEnd > 0; lookback += 1) {
        let prevStart = scanEnd
        while (prevStart > 0 && chars[prevStart - 1] !== "\n") prevStart -= 1
        const prevClean = maskLineSlice(
          chars,
          prevStart,
          scanEnd,
          validAll,
          null,
          allowColonGutter,
        ).clean
        if (prevClean.length > 0) {
          afterHint = prevClean.length > 36 ? prevClean.slice(0, 35).trimEnd() + "…" : prevClean
          break
        }
        scanEnd = prevStart > 0 ? prevStart - 1 : 0
      }
    }

    const lineNo = gutterLine !== null ? gutterLine : baseLine + relLine
    items.push({
      label: formatLabel(f.label),
      severity: typeof f.severity === "string" && f.severity.trim() ? f.severity.trim().toLowerCase() : "high",
      ...(showLine ? { line: lineNo } : {}),
      charLength: Math.max(1, f.end - f.start),
      snippet,
      ...(afterHint ? { afterHint } : {}),
    })
  }
  return items
}

export function formatFindingPreviews(
  text: string,
  allFindings: AuditFinding[],
  activeFindings: AuditFinding[],
  opts: { baseLine?: number; alwaysShowLine?: boolean } = {},
): string {
  const previews = buildFindingPreviews(text, allFindings, activeFindings, { ...opts, maxItems: 3 })
  if (previews.length === 0) return ""
  const lines = previews.map((p) => {
    const meta =
      p.line !== undefined
        ? `Line ${p.line} (${p.label}, ${p.charLength} chars)`
        : `${p.label} (${p.charLength} chars)`
    const suffix = p.afterHint ? ` (after: ${p.afterHint})` : ""
    return `• ${meta}: ${p.snippet}${suffix}`
  })
  if (activeFindings.length > 3) {
    lines.push(`• (+${activeFindings.length - 3} more)`)
  }
  return lines.join("\n")
}

export function buildReviewMessage(
  target: string,
  findings: AuditFinding[],
  text = "",
  allFindings: AuditFinding[] = findings,
  opts: { baseLine?: number; alwaysShowLine?: boolean } = {},
): string {
  const n = findings.length
  const noun = n === 1 ? "1 secret" : n > 1 ? `${n} secrets` : "a suspected secret"
  const headline = `Lacuna found ${noun} in ${target} before sending to the model`
  const previews = formatFindingPreviews(text, allFindings, findings, opts)
  if (previews) {
    return `${headline}:\n${previews}\nHow would you like to proceed?`
  }
  return `${headline}. How would you like to proceed?`
}

function shortPath(rawPath: string, maxLen = 44): string {
  const parts = rawPath.replace(/\\/g, "/").split("/").filter(Boolean)
  if (parts.length === 0) return rawPath
  let kept = parts.slice(-3).join("/")
  if (kept.length > maxLen && parts.length > 2) kept = parts.slice(-2).join("/")
  if (kept.length > maxLen) kept = parts[parts.length - 1]
  return kept.length > maxLen ? "…" + kept.slice(-(maxLen - 1)) : kept
}

function truncateShort(s: string, maxLen = 44): string {
  const clean = (s.split(/\r?\n/)[0] || "").replace(/\s+/g, " ").trim()
  if (clean.length <= maxLen) return clean
  return clean.slice(0, maxLen - 1).trimEnd() + "…"
}

function safeUrlTarget(rawUrl: string, maxLen = 44): string {
  try {
    const u = new URL(rawUrl)
    const pathPart = u.pathname && u.pathname !== "/" ? u.pathname : ""
    return truncateShort(`${u.host}${pathPart}`, maxLen)
  } catch {
    return ""
  }
}

export function extractReadLineOffset(input: unknown): number {
  if (input && typeof input === "object") {
    const raw = (input as Record<string, unknown>).offset
    if (typeof raw === "number" && Number.isFinite(raw) && raw >= 1) {
      return Math.floor(raw)
    }
  }
  return 1
}

/**
 * Build a 1-line `$ <cmd>` context header ONLY for shell/Bash tool calls so Lacuna can
 * disambiguate bare shell stdout (e.g. `uuidgen`, `git rev-parse HEAD`, `printenv SECRET`)
 * without adding file paths to `Read` or prompts.
 */
export function extractShellContext(input: unknown): string | undefined {
  if (!input || typeof input !== "object") return undefined
  const rec = input as Record<string, unknown>
  for (const key of ["filePath", "file_path", "url"]) {
    const val = rec[key]
    if (typeof val === "string" && val.trim()) return undefined
  }
  for (const key of ["command", "cmd"]) {
    const val = rec[key]
    if (typeof val === "string" && val.trim()) {
      const first = (val.trim().split(/\r?\n/)[0] || "").replace(/\s+/g, " ").trim()
      if (!first) return undefined
      const capped = first.length > 118 ? first.slice(0, 118).trimEnd() : first
      return capped ? `$ ${capped}` : undefined
    }
  }
  return undefined
}

async function sanitizeShortSnippet(raw: string, client?: WarmLacunaClient): Promise<string> {
  const first = (raw.split(/\r?\n/)[0] || "").replace(/\s+/g, " ").trim()
  if (!first) return ""
  if (first.length < MIN_SCAN_LENGTH || !/[\s=:/'"]/.test(first)) {
    return truncateShort(first, 44)
  }
  if (client) {
    try {
      const s = await client.scan(first, false)
      if (s && s.sanitizedText !== first) {
        const simplified = s.sanitizedText.replace(/<REDACTED_[A-Z0-9_]+>/g, "<REDACTED>")
        return truncateShort(simplified, 44)
      }
    } catch {
      return ""
    }
  }
  return truncateShort(first, 44)
}

export async function describeToolTarget(
  toolName: string,
  input: unknown,
  client?: WarmLacunaClient,
): Promise<string> {
  const name = toolName || "tool"
  if (input && typeof input === "object") {
    const rec = input as Record<string, unknown>
    if (typeof rec.url === "string" && rec.url.trim()) {
      const safe = safeUrlTarget(rec.url.trim())
      if (safe) return `${name} (${safe})`
    }
    for (const key of ["command", "cmd"]) {
      const val = rec[key]
      if (typeof val === "string" && val.trim()) {
        const safeCmd = await sanitizeShortSnippet(val.trim(), client)
        if (safeCmd) return `${name} (${safeCmd})`
      }
    }
    let pattern = ""
    for (const key of ["pattern", "query"]) {
      const val = rec[key]
      if (typeof val === "string" && val.trim()) {
        pattern = val.trim()
        break
      }
    }
    let filePath = ""
    for (const key of ["filePath", "file_path", "path", "file"]) {
      const val = rec[key]
      if (typeof val === "string" && val.trim()) {
        filePath = val.trim()
        break
      }
    }
    if (pattern) {
      const safePat = truncateShort(await sanitizeShortSnippet(pattern, client), 22)
      if (safePat && filePath) return `${name} ("${safePat}" in ${shortPath(filePath, 24)})`
      if (safePat) return `${name} ("${safePat}")`
    }
    if (filePath) {
      return `${name} (${shortPath(filePath)})`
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
  context?: string,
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
    const s = await client.scan(value, true, "redact", context)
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
          context,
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
        context,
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
  reviewTimeoutMs?: number
  onReviewRequested?: (req: ReviewRequestPayload) => void | Promise<void>
  onStatusChanged?: (status: GuardStatusPayload) => void | Promise<void>
}

export const DEFAULT_REVIEW_TIMEOUT_MS = 300_000
export const MESSAGE_DECISION_TTL_MS = 300_000

/**
 * Stateful, session-scoped Lacuna pre-inference guard controller used by the
 * OpenCode v2 server plugin and RPC handlers.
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
    {
      payload: ReviewRequestPayload
      messageKey?: string
      resolve: (decision: ReviewDecision) => void
      timer?: ReturnType<typeof setTimeout>
    }
  >()
  private readonly messageReviews = new Map<
    string,
    {
      requestId: string
      promise: Promise<ReviewDecision>
      decision?: ReviewDecision
      expiresAt: number
    }
  >()
  private nextReviewId = 1
  private readonly reviewTimeoutMs: number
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
    this.reviewTimeoutMs =
      typeof opts.reviewTimeoutMs === "number" && Number.isFinite(opts.reviewTimeoutMs) && opts.reviewTimeoutMs >= 0
        ? opts.reviewTimeoutMs
        : DEFAULT_REVIEW_TIMEOUT_MS
    this.onReviewRequested = opts.onReviewRequested
    this.onStatusChanged = opts.onStatusChanged
  }

  prewarm(): void {
    void this.client.prewarm().finally(() => this.emitStatus())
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

  private pruneMessageReviews(now = Date.now()): void {
    for (const [key, rec] of this.messageReviews.entries()) {
      if (rec.decision !== undefined && rec.expiresAt <= now) {
        this.messageReviews.delete(key)
      }
    }
  }

  resolveReview(requestId: string, decision: ReviewDecision): boolean {
    const entry = this.pendingReviews.get(requestId)
    if (!entry) return false
    if (entry.timer) clearTimeout(entry.timer)
    this.pendingReviews.delete(requestId)
    if (entry.messageKey) {
      const msgRec = this.messageReviews.get(entry.messageKey)
      if (msgRec && msgRec.requestId === requestId) {
        msgRec.decision = decision
        msgRec.expiresAt = Date.now() + MESSAGE_DECISION_TTL_MS
      }
    }
    entry.resolve(decision)
    return true
  }

  private async askInteractiveUi(
    payload: ReviewRequestPayload,
    messageKey?: string,
  ): Promise<ReviewDecision> {
    if (!this.hasInteractiveUi() || !this.onReviewRequested) {
      return this.headlessAction
    }

    if (messageKey) {
      this.pruneMessageReviews()
      const existing = this.messageReviews.get(messageKey)
      if (existing) {
        if (existing.decision !== undefined) return existing.decision
        // OpenCode Desktop retries POST /prompt after 15s (HTTP 499) with the same messageID.
        // Re-attach to the already-open review dialog instead of emitting a duplicate popup.
        return existing.promise
      }
    }

    let settle!: (decision: ReviewDecision) => void
    const decisionPromise = new Promise<ReviewDecision>((resolve) => {
      settle = resolve
    })
    const entry: {
      payload: ReviewRequestPayload
      messageKey?: string
      resolve: (decision: ReviewDecision) => void
      timer?: ReturnType<typeof setTimeout>
    } = { payload, messageKey, resolve: settle }

    if (this.reviewTimeoutMs > 0) {
      entry.timer = setTimeout(() => {
        if (this.pendingReviews.delete(payload.requestId)) {
          if (messageKey) {
            const msgRec = this.messageReviews.get(messageKey)
            if (msgRec && msgRec.requestId === payload.requestId) {
              msgRec.decision = this.headlessAction
              msgRec.expiresAt = Date.now() + MESSAGE_DECISION_TTL_MS
            }
          }
          settle(this.headlessAction)
        }
      }, this.reviewTimeoutMs)
      if (typeof entry.timer.unref === "function") entry.timer.unref()
    }
    this.pendingReviews.set(payload.requestId, entry)
    if (messageKey) {
      this.messageReviews.set(messageKey, {
        requestId: payload.requestId,
        promise: decisionPromise,
        expiresAt: Date.now() + MESSAGE_DECISION_TTL_MS,
      })
    }

    try {
      await this.onReviewRequested(payload)
    } catch {
      const cur = this.pendingReviews.get(payload.requestId)
      if (cur?.timer) clearTimeout(cur.timer)
      this.pendingReviews.delete(payload.requestId)
      if (messageKey) this.messageReviews.delete(messageKey)
      settle("block")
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
    const engineError = !bin
      ? `lacuna CLI not found — install via: ${INSTALL_CMD}`
      : this.client.lastError || undefined
    return {
      enabled: this.enabled,
      mode: this.mode,
      headlessAction: this.headlessAction,
      guardToolOutputs: this.guardToolOutputs,
      binary: bin ? `${this.client.binVersion} (${bin})` : `NOT FOUND — install via: ${INSTALL_CMD}`,
      engine: this.client.engineStatus(),
      ...(engineError ? { engineError } : {}),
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
    messageID?: string,
  ): Promise<{ action: ReviewDecision; text: string; summary: string; reason?: string }> {
    if (!this.enabled || text.trim().length < MIN_SCAN_LENGTH) {
      return { action: "allow", text, summary: "" }
    }
    const messageKey = messageID ? `${sessionID}:${messageID}` : undefined
    const isRetry = Boolean(messageKey && this.messageReviews.has(messageKey))
    const scanMode: "block" | "redact" =
      this.mode === "block" ||
      (this.mode === "ask" && !this.hasInteractiveUi() && this.headlessAction === "block")
        ? "block"
        : "redact"
    let scan: ScanResult | null
    try {
      scan = await this.client.scan(text, true, scanMode)
    } catch {
      this.emitStatus()
      return { action: "allow", text, summary: "" }
    }
    if (!scan) {
      return { action: "allow", text, summary: "" }
    }
    if (!isRetry) this.stats.promptsScanned += 1
    const allowlist = this.sessionAllowlist(sessionID)
    let { activeFindings, shouldAct } = filterSessionAllowed(scan, allowlist)
    if (!shouldAct && scanMode === "block" && scan.action !== "allow" && text.length > 1500) {
      const fullScan = await this.client.scan(text, false, "redact")
      if (fullScan) {
        scan = fullScan
        ;({ activeFindings, shouldAct } = filterSessionAllowed(scan, allowlist))
      }
    }
    if (!shouldAct) {
      this.emitStatus()
      return { action: "allow", text, summary: "" }
    }

    if (!isRetry) this.stats.secretsDetected += Math.max(1, activeFindings.length)
    const summary = summarizeFindings(activeFindings)
    const hasSpans = scan.sanitizedText !== text

    let decision: ReviewDecision = this.mode === "ask" ? this.headlessAction : this.mode
    if (this.mode === "ask" && this.hasInteractiveUi()) {
      const requestId = `lacuna-req-${this.nextReviewId++}`
      const findings = buildFindingPreviews(text, scan.findings, activeFindings, { maxItems: 5 })
      decision = await this.askInteractiveUi(
        {
          requestId,
          sessionID,
          kind: "prompt",
          target: "your prompt",
          summary,
          message: buildReviewMessage("your prompt", activeFindings, text, scan.findings),
          hasSpans,
          findings,
          totalFindings: Math.max(activeFindings.length, findings.length),
        },
        messageKey,
      )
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
    const scanMode: "block" | "redact" =
      this.mode === "block" ||
      (this.mode === "ask" && !this.hasInteractiveUi() && this.headlessAction === "block")
        ? "block"
        : "redact"
    const shellCtx = extractShellContext(input)
    let scan: ScanResult | null
    try {
      scan = await this.client.scan(outputText, true, scanMode, shellCtx)
    } catch {
      this.emitStatus()
      return { action: "allow", summary: "" }
    }
    if (!scan) {
      return { action: "allow", summary: "" }
    }
    this.stats.toolsScanned += 1
    const allowlist = this.sessionAllowlist(sessionID)
    let { activeFindings, shouldAct } = filterSessionAllowed(scan, allowlist)
    if (!shouldAct && scanMode === "block" && scan.action !== "allow" && outputText.length > 1500) {
      const fullScan = await this.client.scan(outputText, false, "redact", shellCtx)
      if (fullScan) {
        scan = fullScan
        ;({ activeFindings, shouldAct } = filterSessionAllowed(scan, allowlist))
      }
    }
    if (!shouldAct) {
      this.emitStatus()
      return { action: "allow", summary: "" }
    }

    this.stats.secretsDetected += Math.max(1, activeFindings.length)
    const summary = summarizeFindings(activeFindings)
    const target = await describeToolTarget(toolName, input, this.client)
    const baseLine = extractReadLineOffset(input)
    const previewOpts = { baseLine, alwaysShowLine: true }
    const hasSpans = scan.sanitizedText !== outputText

    let decision: ReviewDecision = this.mode === "ask" ? this.headlessAction : this.mode
    if (this.mode === "ask" && this.hasInteractiveUi()) {
      const requestId = `lacuna-req-${this.nextReviewId++}`
      const findings = buildFindingPreviews(outputText, scan.findings, activeFindings, {
        ...previewOpts,
        maxItems: 5,
      })
      decision = await this.askInteractiveUi({
        requestId,
        sessionID,
        kind: "tool",
        target,
        summary,
        message: buildReviewMessage(target, activeFindings, outputText, scan.findings, previewOpts),
        hasSpans,
        findings,
        totalFindings: Math.max(activeFindings.length, findings.length),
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
        shellCtx,
      )
      if (budget.changed) {
        this.stats.redacted += 1
        this.emitStatus()
        return { action: "redact", summary, updatedResult: redacted }
      }
    }

    this.stats.blocked += 1
    this.emitStatus()
    const previews = formatFindingPreviews(outputText, scan.findings, activeFindings, previewOpts)
    const detail = previews ? `\n${previews}` : ""
    return {
      action: "block",
      summary,
      withholdMessage: `Lacuna withheld ${target} before inference (${summary}).${detail}`,
    }
  }

  close(): void {
    for (const entry of this.pendingReviews.values()) {
      if (entry.timer) clearTimeout(entry.timer)
      entry.resolve("block")
    }
    this.pendingReviews.clear()
    this.messageReviews.clear()
    this.client.close()
  }
}
