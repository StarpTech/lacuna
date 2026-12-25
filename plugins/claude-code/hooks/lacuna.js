// Helper functions for the Lacuna Claude Code mod.
// Pure ES module with zero Node.js imports and zero secret regexes:
// all detection and redaction comes strictly from the local `lacuna` binary.

export const MIN_SCAN_LENGTH = 4
export const MAX_SCAN_CHARS = 150_000
export const MAX_LEAF_SCANS = 24
export const INSTALL_CMD =
  'curl -fsSL https://raw.githubusercontent.com/leverage-computer/lacuna/main/install.sh | sh'

const DEFAULT_FALLBACK_PATHS = [
  'lacuna',
  '/opt/homebrew/bin/lacuna',
  '/usr/local/bin/lacuna',
]

export function createWorkerState() {
  return {
    supported: true,
    token: null,
    pid: null,
    ready: false,
    stdoutBuf: '',
    nextId: 1,
    lock: Promise.resolve(),
    warmScans: 0,
    coldScans: 0,
    lastLatencyMs: null,
  }
}

/**
 * Resolve the local `lacuna` binary path (userConfig -> PATH -> ~/.local/bin/lacuna).
 * Declared with `function` so Claude Code static analysis can track `$` calls.
 */
export async function resolveLacunaBinary($, configuredPath) {
  const candidates = []
  const trimmed = typeof configuredPath === 'string' ? configuredPath.trim() : ''
  if (trimmed) candidates.push(trimmed)

  candidates.push('lacuna')

  let home = ''
  try {
    home = (await $.env.get('HOME')) || ''
  } catch {
    home = ''
  }
  if (home) {
    const cleanHome = home.replace(/\/$/, '')
    candidates.push(cleanHome + '/.local/bin/lacuna')
    candidates.push(cleanHome + '/.cargo/bin/lacuna')
  }
  for (const fallback of DEFAULT_FALLBACK_PATHS) {
    if (!candidates.includes(fallback)) candidates.push(fallback)
  }

  for (const bin of candidates) {
    try {
      const res = await $.process.run([bin, '--version'], { timeoutMs: 5000 })
      if (res.exitCode === 0) {
        const version = (res.stdout || res.stderr || '').trim() || 'lacuna'
        return { bin, version }
      }
    } catch {
      // Try next candidate
    }
  }
  return null
}

/**
 * Start a persistent warm `lacuna --serve` worker via `$.process.open` (Claude Code >= 2.1.336).
 * Returns immediately (~2 ms) while ONNX Runtime loads asynchronously in the background.
 */
export async function openWarmWorker($, bin, worker) {
  if (!worker || !worker.supported) return false
  if (worker.token) return true
  try {
    const opened = await $.process.open({ argv: [bin, '--serve'] })
    if (!opened || !opened.token) {
      worker.supported = false
      return false
    }
    worker.token = opened.token
    worker.pid = typeof opened.pid === 'number' ? opened.pid : null
    worker.ready = false
    worker.stdoutBuf = ''
    return true
  } catch {
    // Claude Code < 2.1.336 (no $.process.open) or host policy refused open -> one-shot fallback
    worker.supported = false
    worker.token = null
    worker.pid = null
    worker.ready = false
    worker.stdoutBuf = ''
    return false
  }
}

/**
 * Cleanly terminate the held warm worker child process.
 */
export async function closeWarmWorker($, worker) {
  if (!worker) return
  const tok = worker.token
  worker.token = null
  worker.pid = null
  worker.ready = false
  worker.stdoutBuf = ''
  if (!tok) return
  try {
    await $.process.end({ token: tok })
  } catch {
    // Ignore if stdin already closed
  }
  try {
    await $.process.close({ token: tok })
  } catch {
    // Already exited or closed
  }
}

/**
 * Read one newline-delimited stdout line from the warm worker (ignoring stderr pieces).
 * Returns null if the worker exited before producing a complete line.
 */
async function readStdoutLine($, worker) {
  while (true) {
    const nl = worker.stdoutBuf.indexOf('\n')
    if (nl !== -1) {
      const line = worker.stdoutBuf.slice(0, nl).trim()
      worker.stdoutBuf = worker.stdoutBuf.slice(nl + 1)
      if (line.length > 0) return line
      continue
    }
    if (!worker.token) return null
    const piece = await $.process.read({ token: worker.token })
    if (!piece || piece.exit !== undefined) {
      return null
    }
    if (piece.stream === 'stdout' && typeof piece.text === 'string') {
      worker.stdoutBuf += piece.text
    }
  }
}

function normalizeScanResult(parsed, originalText, warm) {
  const findings = Array.isArray(parsed.findings) ? parsed.findings : []
  const sanitized =
    typeof parsed.sanitized_text === 'string' ? parsed.sanitized_text : originalText
  const finalSanitized =
    originalText.length > MAX_SCAN_CHARS
      ? sanitized + originalText.slice(MAX_SCAN_CHARS)
      : sanitized
  return {
    action: parsed.action || 'allow',
    sanitizedText: finalSanitized,
    findings,
    latencyMs: typeof parsed.latency_ms === 'number' ? parsed.latency_ms : null,
    warm,
  }
}

/**
 * Execute one serialized NDJSON scan over the warm `lacuna --serve` worker.
 * Returns null if `--serve` is unsupported (caller should fall back to `$.process.run`).
 * Throws if an already-ready worker fails even after a single transparent restart.
 */
async function scanViaWarmWorker($, bin, payload, originalText, worker, scanMode = 'redact', scanContext = '') {
  for (let attempt = 0; attempt < 2; attempt += 1) {
    if (!worker.token) {
      const opened = await openWarmWorker($, bin, worker)
      if (!opened) return null
    }

    if (!worker.ready) {
      const handshakeLine = await readStdoutLine($, worker)
      if (!handshakeLine) {
        // Exited before ready (e.g. older lacuna CLI without --serve) -> disable warm mode & fallback
        await closeWarmWorker($, worker)
        worker.supported = false
        return null
      }
      let handshake
      try {
        handshake = JSON.parse(handshakeLine)
      } catch {
        await closeWarmWorker($, worker)
        worker.supported = false
        return null
      }
      if (!handshake || handshake.ready !== true) {
        await closeWarmWorker($, worker)
        worker.supported = false
        return null
      }
      worker.ready = true
    }

    const reqId = worker.nextId
    worker.nextId += 1
    try {
      const req = { id: reqId, text: payload, mode: scanMode }
      if (scanContext) req.context = scanContext
      await $.process.send({
        token: worker.token,
        text: JSON.stringify(req) + '\n',
      })
      const respLine = await readStdoutLine($, worker)
      if (!respLine) {
        // Worker crashed mid-session; respawn once on first attempt
        await closeWarmWorker($, worker)
        if (attempt === 0) continue
        throw new Error('lacuna warm worker exited unexpectedly')
      }
      const parsed = JSON.parse(respLine)
      if (parsed && typeof parsed.error === 'string') {
        throw new Error('lacuna worker error: ' + parsed.error)
      }
      worker.warmScans += 1
      if (typeof parsed.latency_ms === 'number') {
        worker.lastLatencyMs = parsed.latency_ms
      }
      return normalizeScanResult(parsed, originalText, true)
    } catch (err) {
      await closeWarmWorker($, worker)
      if (attempt === 0 && worker.supported) continue
      throw err
    }
  }
  return null
}

/**
 * Scan text locally with Lacuna (~6-15 ms over persistent warm `--serve` worker,
 * with automatic one-shot `$.process.run` fallback on older Claude Code / older binaries).
 * Pass `scanMode = 'block'` to enable multi-chunk fail-fast early-exit when redaction is not needed.
 * Never logs or exposes raw secret text.
 */
export async function scanWithLacuna($, bin, text, worker, scanMode = 'redact', scanContext = '') {
  const payload = text.length > MAX_SCAN_CHARS ? text.slice(0, MAX_SCAN_CHARS) : text
  const mode = scanMode === 'block' ? 'block' : 'redact'

  if (worker && worker.supported) {
    // Serialize pipe access across concurrent tool calls without capturing `$`
    let release
    const prev = worker.lock
    worker.lock = new Promise((resolve) => {
      release = resolve
    })
    await prev
    try {
      const warmRes = await scanViaWarmWorker($, bin, payload, text, worker, mode, scanContext)
      if (warmRes) return warmRes
    } finally {
      release()
    }
  }

  // Fallback: one-shot process invocation
  const argv = mode === 'block' ? [bin, '--json'] : [bin, '--redact', '--json']
  const res = await $.process.run(argv, {
    stdin: payload,
    timeoutMs: 25_000,
  })
  if (res.exitCode !== 0 && !res.stdout) {
    throw new Error('lacuna exited with code ' + res.exitCode + ': ' + (res.stderr || '').trim())
  }
  const parsed = JSON.parse(res.stdout)
  if (worker) {
    worker.coldScans += 1
    if (typeof parsed.latency_ms === 'number') {
      worker.lastLatencyMs = parsed.latency_ms
    }
  }
  return normalizeScanResult(parsed, text, false)
}

/**
 * Filter findings against the in-memory per-session SHA-256 false-positive allowlist.
 * Returns { activeFindings, shouldAct }.
 */
export function filterSessionAllowed(scan, allowedHashes) {
  if (scan.action === 'allow') {
    return { activeFindings: [], shouldAct: false }
  }
  if (scan.findings.length === 0) {
    // Rubric-only flag with 0 localized spans
    return { activeFindings: [], shouldAct: true }
  }
  const activeFindings = scan.findings.filter((f) => {
    const hash = typeof f.secret_sha256_prefix === 'string' ? f.secret_sha256_prefix : ''
    return !hash || !allowedHashes.has(hash)
  })
  return {
    activeFindings,
    shouldAct: activeFindings.length > 0,
  }
}

/**
 * Record finding SHA-256 prefixes in the per-session allowlist (never stores raw secrets).
 */
export function rememberAllowedFindings(findings, allowedHashes) {
  let added = 0
  for (const f of findings) {
    const hash = typeof f.secret_sha256_prefix === 'string' ? f.secret_sha256_prefix : ''
    if (hash && !allowedHashes.has(hash)) {
      allowedHashes.add(hash)
      added += 1
    }
  }
  return added
}

export function formatLabel(label) {
  if (typeof label !== 'string' || !label.trim()) return 'secret'
  return label.trim().toLowerCase().replace(/_/g, ' ')
}

/**
 * Format a concise human-readable summary of findings (zero raw secrets, zero SHA clutter).
 */
export function summarizeFindings(findings) {
  if (!findings || findings.length === 0) {
    return 'suspected secret'
  }
  const labels = []
  for (const f of findings) {
    const lbl = formatLabel(f && f.label)
    if (!labels.includes(lbl)) labels.push(lbl)
  }
  return labels.slice(0, 3).join(', ') + (labels.length > 3 ? ` +${labels.length - 3}` : '')
}

function stripReadGutter(s) {
  const m = s.match(/^\s*(\d+)(?:→|\|\s|\t)(.*)$/)
  if (!m) return { text: s, gutterLine: null, strippedChars: 0 }
  const line = parseInt(m[1], 10)
  return {
    text: m[2],
    gutterLine: Number.isFinite(line) && line >= 1 ? line : null,
    strippedChars: s.length - m[2].length,
  }
}

function maskLineSlice(chars, lineStart, lineEnd, validAll, focusStart) {
  let masked = ''
  let cursor = lineStart
  let focusPos = -1
  for (const other of validAll) {
    const os = Math.max(other.start, lineStart)
    const oe = Math.min(other.end, lineEnd)
    if (oe <= lineStart || os >= lineEnd || os >= oe) continue
    if (os > cursor) {
      masked += chars.slice(cursor, os).join('')
    }
    if (focusStart !== null && other.start === focusStart && focusPos === -1) {
      focusPos = masked.length
    }
    masked += '<REDACTED>'
    cursor = Math.max(cursor, oe)
  }
  if (cursor < lineEnd) {
    masked += chars.slice(cursor, lineEnd).join('')
  }
  const { text: withoutGutter, gutterLine, strippedChars } = stripReadGutter(masked)
  const adjustedFocus = focusPos >= 0 ? Math.max(0, focusPos - strippedChars) : -1
  const clean = withoutGutter.replace(/[\r\t]+/g, ' ').trim()
  return { clean, gutterLine, focusPos: adjustedFocus }
}

/**
 * Build concise, human-friendly, zero-raw-secret line previews so the user can immediately
 * tell what leaked and where, without raw secrets or noisy hashes.
 */
export function formatFindingPreviews(text, allFindings, activeFindings, opts = {}) {
  if (typeof text !== 'string' || !text || !Array.isArray(activeFindings) || activeFindings.length === 0) {
    return ''
  }
  const chars = Array.from(text)
  const validAll = (Array.isArray(allFindings) ? allFindings : activeFindings)
    .filter((f) => f && typeof f.start === 'number' && typeof f.end === 'number' && f.start >= 0 && f.end > f.start)
    .slice()
    .sort((a, b) => a.start - b.start)

  const baseLine = typeof opts.baseLine === 'number' && opts.baseLine >= 1 ? Math.floor(opts.baseLine) : 1
  const showLine = Boolean(opts.alwaysShowLine) || text.includes('\n') || baseLine > 1

  const lines = []
  const shown = activeFindings.slice(0, 3)
  for (const f of shown) {
    if (typeof f.start !== 'number' || typeof f.end !== 'number' || f.start < 0 || f.end <= f.start) {
      continue
    }
    const start = Math.min(f.start, chars.length)
    let relLine = 0
    let lineStart = 0
    for (let i = 0; i < start; i += 1) {
      if (chars[i] === '\n') {
        relLine += 1
        lineStart = i + 1
      }
    }
    let lineEnd = chars.length
    for (let i = start; i < chars.length; i += 1) {
      if (chars[i] === '\n') {
        lineEnd = i
        break
      }
    }

    const { clean, gutterLine, focusPos } = maskLineSlice(chars, lineStart, lineEnd, validAll, f.start)
    let snippet = clean
    if (clean.length > 84) {
      const center = focusPos >= 0 ? focusPos : 0
      const winStart = Math.max(0, center - 28)
      const winEnd = Math.min(clean.length, winStart + 84)
      snippet =
        (winStart > 0 ? '…' : '') +
        clean.slice(winStart, winEnd).trim() +
        (winEnd < clean.length ? '…' : '')
    }

    // If the matched line has almost no non-secret context (e.g. a bare value or array item),
    // include the scrubbed preceding non-empty line so the user can tell what it belongs to.
    const nonSecretContext = clean.replace(/<REDACTED>/g, '').replace(/[^a-zA-Z0-9]/g, '')
    let afterHint = ''
    if (nonSecretContext.length < 6 && lineStart > 0) {
      let scanEnd = lineStart - 1
      for (let lookback = 0; lookback < 2 && scanEnd > 0; lookback += 1) {
        let prevStart = scanEnd
        while (prevStart > 0 && chars[prevStart - 1] !== '\n') prevStart -= 1
        const prevMasked = maskLineSlice(chars, prevStart, scanEnd, validAll, null).clean
        if (prevMasked.length > 0) {
          const shortPrev = prevMasked.length > 36 ? prevMasked.slice(0, 35).trimEnd() + '…' : prevMasked
          afterHint = ` (after: ${shortPrev})`
          break
        }
        scanEnd = prevStart > 0 ? prevStart - 1 : 0
      }
    }

    const lbl = formatLabel(f.label)
    const spanLen = Math.max(1, f.end - f.start)
    const lineNo = gutterLine !== null ? gutterLine : baseLine + relLine
    const meta = showLine ? `Line ${lineNo} (${lbl}, ${spanLen} chars)` : `${lbl} (${spanLen} chars)`
    lines.push(`• ${meta}: ${snippet}${afterHint}`)
  }
  if (activeFindings.length > 3) {
    lines.push(`• (+${activeFindings.length - 3} more)`)
  }
  return lines.join('\n')
}

/**
 * Format the interactive confirmation question shown via $.ui.ask().
 */
export function buildAskQuestion(targetDesc, findings, text = '', allFindings = findings, opts = {}) {
  const count = findings.length
  const noun = count === 1 ? '1 secret' : count > 1 ? `${count} secrets` : 'a suspected secret'
  const headline = `Lacuna found ${noun} in ${targetDesc} before sending to Claude`
  const previews = formatFindingPreviews(text, allFindings, findings, opts)
  if (previews) {
    return `${headline}:\n${previews}\nHow would you like to proceed?`
  }
  return `${headline}. How would you like to proceed?`
}

/**
 * Extract human-readable text that the model will see from a ToolCallResult.
 */
export function extractToolOutputText(out) {
  if (!out || typeof out !== 'object') return ''
  if (typeof out.text === 'string' && out.text.length > 0) {
    return out.text
  }
  if (Array.isArray(out.content)) {
    const parts = []
    for (const block of out.content) {
      if (block && typeof block === 'object' && block.type === 'text' && typeof block.text === 'string') {
        parts.push(block.text)
      }
    }
    if (parts.length > 0) return parts.join('\n')
  }
  if (typeof out.result === 'string') {
    return out.result
  }
  if (out.result && typeof out.result === 'object') {
    const chunks = []
    collectStrings(out.result, chunks, 0)
    return chunks.join('\n')
  }
  return ''
}

function collectStrings(value, acc, depth) {
  if (depth > 8 || acc.length >= 64 || value == null) return
  if (typeof value === 'string') {
    if (value.trim().length >= MIN_SCAN_LENGTH) acc.push(value)
    return
  }
  if (Array.isArray(value)) {
    for (const item of value) collectStrings(item, acc, depth + 1)
    return
  }
  if (typeof value === 'object') {
    for (const key of Object.keys(value)) {
      collectStrings(value[key], acc, depth + 1)
    }
  }
}

/**
 * Recursively redact secret-bearing string leaves inside `out.result` (and MCP `out.content`)
 * while preserving the tool's exact structured output schema.
 */
export async function redactToolOutput(
  $,
  bin,
  out,
  initialScan,
  initialText,
  allowedHashes,
  worker,
  scanContext = '',
) {
  // Fast path: string result matching the already-scanned text (zero extra IPC call)
  if (typeof out.result === 'string') {
    if (out.result === initialText) {
      return {
        changed: initialScan.sanitizedText !== out.result,
        result: initialScan.sanitizedText,
        content: undefined,
      }
    }
    const s = await scanWithLacuna($, bin, out.result, worker, 'redact', scanContext)
    const { shouldAct } = filterSessionAllowed(s, allowedHashes)
    if (shouldAct && s.sanitizedText !== out.result) {
      return { changed: true, result: s.sanitizedText, content: undefined }
    }
    return { changed: false, result: out.result, content: undefined }
  }

  // Structured object/array result (e.g. Bash { stdout, stderr }, Read { type, file: { content } }, MCP)
  const budget = { remaining: MAX_LEAF_SCANS, changed: false }
  const nextResult = await redactValue(
    $,
    bin,
    out.result,
    initialScan,
    initialText,
    allowedHashes,
    budget,
    0,
    worker,
    scanContext,
  )

  let nextContent
  if (Array.isArray(out.content)) {
    nextContent = []
    for (const block of out.content) {
      if (
        block &&
        typeof block === 'object' &&
        block.type === 'text' &&
        typeof block.text === 'string' &&
        block.text.trim().length >= MIN_SCAN_LENGTH
      ) {
        if (block.text === initialText) {
          if (initialScan.sanitizedText !== block.text) {
            budget.changed = true
            nextContent.push({ ...block, text: initialScan.sanitizedText })
          } else {
            nextContent.push(block)
          }
        } else if (budget.remaining > 0) {
          budget.remaining -= 1
          const s = await scanWithLacuna($, bin, block.text, worker, 'redact', scanContext)
          const { shouldAct } = filterSessionAllowed(s, allowedHashes)
          if (shouldAct && s.sanitizedText !== block.text) {
            budget.changed = true
            nextContent.push({ ...block, text: s.sanitizedText })
          } else {
            nextContent.push(block)
          }
        } else {
          nextContent.push(block)
        }
      } else {
        nextContent.push(block)
      }
    }
  }

  return {
    changed: budget.changed,
    result: nextResult,
    content: nextContent,
  }
}

async function redactValue(
  $,
  bin,
  value,
  initialScan,
  initialText,
  allowedHashes,
  budget,
  depth,
  worker,
  scanContext = '',
) {
  if (depth > 8 || value == null) return value
  if (typeof value === 'string') {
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
    const s = await scanWithLacuna($, bin, value, worker, 'redact', scanContext)
    const { shouldAct } = filterSessionAllowed(s, allowedHashes)
    if (shouldAct && s.sanitizedText !== value) {
      budget.changed = true
      return s.sanitizedText
    }
    return value
  }
  if (Array.isArray(value)) {
    const arr = []
    for (const item of value) {
      arr.push(
        await redactValue(
          $,
          bin,
          item,
          initialScan,
          initialText,
          allowedHashes,
          budget,
          depth + 1,
          worker,
          scanContext,
        ),
      )
    }
    return arr
  }
  if (typeof value === 'object') {
    const copy = {}
    for (const key of Object.keys(value)) {
      copy[key] = await redactValue(
        $,
        bin,
        value[key],
        initialScan,
        initialText,
        allowedHashes,
        budget,
        depth + 1,
        worker,
        scanContext,
      )
    }
    return copy
  }
  return value
}

function shortPath(rawPath, maxLen = 44) {
  const parts = String(rawPath || '')
    .replace(/\\/g, '/')
    .split('/')
    .filter(Boolean)
  if (parts.length === 0) return String(rawPath || '')
  let kept = parts.slice(-3).join('/')
  if (kept.length > maxLen && parts.length > 2) {
    kept = parts.slice(-2).join('/')
  }
  if (kept.length > maxLen) {
    kept = parts[parts.length - 1]
  }
  return kept.length > maxLen ? '…' + kept.slice(-(maxLen - 1)) : kept
}

function truncateShort(s, maxLen = 44) {
  const clean = String(s || '')
    .split(/\r?\n/)[0]
    .replace(/\s+/g, ' ')
    .trim()
  if (clean.length <= maxLen) return clean
  return clean.slice(0, maxLen - 1).trimEnd() + '…'
}

function safeUrlTarget(rawUrl, maxLen = 44) {
  try {
    const u = new URL(String(rawUrl))
    const pathPart = u.pathname && u.pathname !== '/' ? u.pathname : ''
    return truncateShort(`${u.host}${pathPart}`, maxLen)
  } catch {
    return ''
  }
}

export function extractReadLineOffset(e) {
  const src = e && typeof e.input === 'object' && e.input ? e.input : e
  const raw = src && typeof src.offset === 'number' ? src.offset : e && typeof e.offset === 'number' ? e.offset : 1
  return Number.isFinite(raw) && raw >= 1 ? Math.floor(raw) : 1
}

function readToolField(e, keys) {
  for (const obj of [e, e && typeof e.input === 'object' ? e.input : null]) {
    if (!obj) continue
    for (const k of keys) {
      if (typeof obj[k] === 'string' && obj[k].trim()) return obj[k].trim()
    }
  }
  return ''
}

/**
 * Build a 1-line `$ <cmd>` context header ONLY for shell/Bash tool calls so Lacuna can
 * disambiguate bare shell stdout (e.g. `uuidgen`, `git rev-parse HEAD`, `printenv SECRET`)
 * without adding file paths to `Read` or prompts.
 */
export function extractShellContext(e) {
  if (readToolField(e, ['file_path', 'filePath', 'url'])) return ''
  const cmd = readToolField(e, ['command', 'cmd'])
  if (!cmd) return ''
  const first = (cmd.split(/\r?\n/)[0] || '').replace(/\s+/g, ' ').trim()
  if (!first) return ''
  const capped = first.length > 118 ? first.slice(0, 118).trimEnd() : first
  return capped ? '$ ' + capped : ''
}

async function sanitizeShortSnippet($, bin, raw, worker) {
  const firstLine = String(raw || '')
    .split(/\r?\n/)[0]
    .replace(/\s+/g, ' ')
    .trim()
  if (!firstLine) return ''
  // Simple single-word commands like "env" or "ls" cannot hold a secret; skip extra scan
  if (firstLine.length < MIN_SCAN_LENGTH || !/[\s=:/'"]/.test(firstLine)) {
    return truncateShort(firstLine, 44)
  }
  if (bin) {
    try {
      const s = await scanWithLacuna($, bin, firstLine, worker)
      if (s && s.sanitizedText !== firstLine) {
        const simplified = s.sanitizedText.replace(/<REDACTED_[A-Z0-9_]+>/g, '<REDACTED>')
        return truncateShort(simplified, 44)
      }
    } catch {
      return ''
    }
  }
  return truncateShort(firstLine, 44)
}

/**
 * Describe a tool call concisely without exposing secrets:
 * - Read: "Read (deploy/prod/.env)"
 * - Bash: "Bash (git log -n 5)" (command sanitized via warm Lacuna if non-trivial)
 * - Grep: "Grep (\"token\" in tests/)"
 * - WebFetch: "WebFetch (docs.example.com/api)" (userinfo & query stripped)
 */
export async function describeToolTarget(e, $, bin, worker) {
  const tool = typeof e.tool === 'string' && e.tool ? e.tool : 'tool'
  const url = readToolField(e, ['url'])
  if (url) {
    const safe = safeUrlTarget(url)
    if (safe) return `${tool} (${safe})`
  }
  const cmd = readToolField(e, ['command', 'cmd'])
  if (cmd) {
    const safeCmd = await sanitizeShortSnippet($, bin, cmd, worker)
    if (safeCmd) return `${tool} (${safeCmd})`
  }
  const pattern = readToolField(e, ['pattern', 'query'])
  const filePath = readToolField(e, ['file_path', 'filePath', 'path', 'file'])
  if (pattern) {
    const safePat = await sanitizeShortSnippet($, bin, pattern, worker)
    const patShort = safePat ? truncateShort(safePat, 22) : ''
    if (patShort && filePath) return `${tool} ("${patShort}" in ${shortPath(filePath, 24)})`
    if (patShort) return `${tool} ("${patShort}")`
  }
  if (filePath) {
    return `${tool} (${shortPath(filePath)})`
  }
  return `${tool} output`
}

export function formatEngineStatus(worker) {
  if (!worker) return 'one-shot'
  const last =
    typeof worker.lastLatencyMs === 'number' ? `, last ${worker.lastLatencyMs.toFixed(1)} ms` : ''
  if (!worker.supported) {
    return `one-shot fallback (${worker.coldScans} scan(s)${last}; upgrade lacuna for --serve warm worker)`
  }
  if (worker.token && worker.ready) {
    const pidPart = worker.pid ? `pid ${worker.pid}, ` : ''
    return `warm worker ready (${pidPart}${worker.warmScans} scan(s)${last})`
  }
  if (worker.token) {
    const pidPart = worker.pid ? `pid ${worker.pid}` : 'starting'
    return `warm worker pre-warming (${pidPart})`
  }
  return 'warm worker (starts on first scan)'
}
