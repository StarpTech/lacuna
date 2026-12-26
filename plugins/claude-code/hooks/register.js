import {
  INSTALL_CMD,
  MIN_SCAN_LENGTH,
  buildAskQuestion,
  closeWarmWorker,
  createWorkerState,
  decodeBase64Utf8,
  describeAttachmentTarget,
  describeToolTarget,
  extractReadLineOffset,
  extractShellContext,
  extractToolOutputText,
  filterSessionAllowed,
  formatEngineStatus,
  formatFindingPreviews,
  isBinaryMediaType,
  openWarmWorker,
  redactToolOutput,
  rememberAllowedFindings,
  resolveLacunaBinary,
  scanWithLacuna,
  shouldScanAttachment,
  summarizeFindings,
} from './lacuna.js'

const OPT_REDACT_SEND = 'Redact & send'
const OPT_REDACT_CONTINUE = 'Redact & continue'
const OPT_FALSE_POSITIVE = 'Continue (false positive)'
const OPT_CANCEL = 'Cancel'
const OPT_WITHHOLD = 'Withhold from Claude'

const VALID_MODES = new Set(['ask', 'redact', 'block'])

async function ensureBinary($, state) {
  if (state.resolvedBin) return state.resolvedBin
  const found = await resolveLacunaBinary($, state.configuredBinary)
  if (found) {
    state.resolvedBin = found.bin
    state.resolvedVersion = found.version
    return state.resolvedBin
  }
  if (!state.warnedMissing) {
    state.warnedMissing = true
    $.ui.status('lacuna CLI not found — install with: ' + INSTALL_CMD)
  }
  return null
}

export function register(on, options = {}) {
  const state = {
    enabled: true,
    mode: VALID_MODES.has(options.mode) ? options.mode : 'ask',
    headlessAction: options.headless_action === 'redact' ? 'redact' : 'block',
    guardToolOutputs: options.guard_tool_outputs !== false,
    configuredBinary: typeof options.binary_path === 'string' ? options.binary_path : '',
    isInteractive: true,
    resolvedBin: null,
    resolvedVersion: '',
    warnedMissing: false,
    worker: createWorkerState(),
  }

  // Per-session false-positive allowlist storing ONLY 16-char SHA-256 prefixes (never raw secrets)
  const allowedHashes = new Set()

  const stats = {
    promptsScanned: 0,
    attachmentsScanned: 0,
    toolsScanned: 0,
    secretsDetected: 0,
    redacted: 0,
    blocked: 0,
    falsePositivesAllowed: 0,
  }

  // 1. Session startup: detect local `lacuna` binary, pre-warm `--serve` in interactive sessions, register `/lacuna`
  on('session.start', async ($, e, next) => {
    state.isInteractive = e.isInteractive !== false
    const bin = await ensureBinary($, state)
    // Pre-warm the persistent ONNX worker in interactive sessions so even prompt #1 runs in ~6-15 ms.
    // Returns immediately (~2 ms) while ONNX loads in the background.
    if (bin && state.isInteractive) {
      await openWarmWorker($, bin, state.worker)
    }
    try {
      await $.command.register({
        name: 'lacuna',
        description: 'Inspect or configure Lacuna pre-inference secret guard',
        argumentHint: '[status | mode ask|redact|block | on | off | reset]',
      })
    } catch {
      // Ignore if already registered
    }
    return next(e)
  })

  // Cleanly stop the persistent warm worker when the session ends
  on('session.end', async ($, e, next) => {
    await closeWarmWorker($, state.worker)
    return next(e)
  })

  // 2. Guard user prompts (and plain-text document attachments) BEFORE they leave for the inference provider
  on('prompt.submit', async ($, e, next) => {
    if (!state.enabled) return next(e)
    if (e.command && e.command.name === 'lacuna') return next(e)

    const text = typeof e.text === 'string' ? e.text : ''
    const docAttachments = Array.isArray(e.attachments)
      ? e.attachments.filter(
          (att) =>
            att &&
            typeof att === 'object' &&
            att.type === 'document' &&
            typeof att.id === 'string' &&
            att.id.length > 0 &&
            !isBinaryMediaType(att.mediaType),
        )
      : []
    const hasPromptText = text.trim().length >= MIN_SCAN_LENGTH
    if (!hasPromptText && docAttachments.length === 0) return next(e)

    const bin = await ensureBinary($, state)
    if (!bin) return next(e)

    let nextPromptText = text

    if (hasPromptText) {
      stats.promptsScanned += 1
      const scanMode =
        state.mode === 'block' ||
        (state.mode === 'ask' && !state.isInteractive && state.headlessAction === 'block')
          ? 'block'
          : 'redact'
      let scan = await scanWithLacuna($, bin, text, state.worker, scanMode)
      let { activeFindings, shouldAct } = filterSessionAllowed(scan, allowedHashes)
      // If a fail-fast block scan on a large input stopped on a previously-allowed FP hash,
      // re-scan the full document so no later secret can slip through.
      if (!shouldAct && scanMode === 'block' && scan.action !== 'allow' && text.length > 1500) {
        scan = await scanWithLacuna($, bin, text, state.worker, 'redact')
        ;({ activeFindings, shouldAct } = filterSessionAllowed(scan, allowedHashes))
      }
      if (shouldAct) {
        stats.secretsDetected += Math.max(1, activeFindings.length)
        const summary = summarizeFindings(activeFindings)
        const canRewrite = !e.command && scan.sanitizedText !== text

        let decision = state.mode
        if (state.mode === 'ask') {
          if (!state.isInteractive) {
            decision = state.headlessAction
          } else {
            const choices = canRewrite
              ? [OPT_REDACT_SEND, OPT_FALSE_POSITIVE, OPT_CANCEL]
              : [OPT_CANCEL, OPT_FALSE_POSITIVE]
            let answer = OPT_CANCEL
            try {
              answer = await $.ui.ask(
                buildAskQuestion('your prompt', activeFindings, text, scan.findings),
                {
                  header: 'Lacuna',
                  options: choices,
                },
              )
            } catch {
              // Dismissed (Esc) or non-interactive host -> fail safe
              answer = OPT_CANCEL
            }

            if (answer === OPT_REDACT_SEND && canRewrite) {
              decision = 'redact'
            } else if (answer === OPT_FALSE_POSITIVE) {
              decision = 'allow'
            } else {
              decision = 'block'
            }
          }
        }

        if (decision === 'allow') {
          rememberAllowedFindings(activeFindings, allowedHashes)
          stats.falsePositivesAllowed += 1
          $.ui.log(`Allowed prompt as false positive (${summary})`)
        } else if (decision === 'redact' && canRewrite) {
          stats.redacted += 1
          $.ui.toast(`Redacted secret in prompt before inference (${summary})`)
          nextPromptText = scan.sanitizedText
        } else {
          stats.blocked += 1
          const promptPreviews = formatFindingPreviews(text, scan.findings, activeFindings)
          const promptDetail = promptPreviews
            ? ` — ${promptPreviews.split('\n').map((l) => l.replace(/^•\s*/, '')).join(' | ')}. `
            : ` (${summary}). `
          return {
            drop: `Lacuna blocked your prompt before inference${promptDetail}Edit the prompt or run /lacuna mode ask to review interactively.`,
          }
        }
      }
    }

    // Also scan attached UTF-8 text documents (binary formats fail strict UTF-8 decoding and are skipped).
    if (docAttachments.length > 0) {
      for (const att of docAttachments) {
        let media = null
        try {
          media = await $.prompt.media({ id: att.id })
        } catch {
          media = null
        }
        if (!media || typeof media.base64 !== 'string' || isBinaryMediaType(media.mediaType)) {
          continue
        }
        const docText = decodeBase64Utf8(media.base64)
        if (docText.trim().length < MIN_SCAN_LENGTH) continue

        stats.attachmentsScanned += 1
        // prompt.submit cannot rewrite attachment bytes in place, so fail-fast block scan is sufficient
        let scan = await scanWithLacuna($, bin, docText, state.worker, 'block')
        let { activeFindings, shouldAct } = filterSessionAllowed(scan, allowedHashes)
        if (!shouldAct && scan.action !== 'allow' && docText.length > 1500) {
          scan = await scanWithLacuna($, bin, docText, state.worker, 'redact')
          ;({ activeFindings, shouldAct } = filterSessionAllowed(scan, allowedHashes))
        }
        if (!shouldAct) continue

        stats.secretsDetected += Math.max(1, activeFindings.length)
        const summary = summarizeFindings(activeFindings)
        const docTarget = att.filename ? `attached file (${att.filename})` : 'attached text file'

        let decision = 'block'
        if (state.mode === 'ask' && state.isInteractive) {
          let answer = OPT_CANCEL
          try {
            answer = await $.ui.ask(
              buildAskQuestion(docTarget, activeFindings, docText, scan.findings, {
                alwaysShowLine: true,
              }),
              {
                header: 'Lacuna',
                options: [OPT_CANCEL, OPT_FALSE_POSITIVE],
              },
            )
          } catch {
            answer = OPT_CANCEL
          }
          decision = answer === OPT_FALSE_POSITIVE ? 'allow' : 'block'
        }

        if (decision === 'allow') {
          rememberAllowedFindings(activeFindings, allowedHashes)
          stats.falsePositivesAllowed += 1
          $.ui.log(`Allowed ${docTarget} as false positive (${summary})`)
          continue
        }

        stats.blocked += 1
        const docPreviews = formatFindingPreviews(docText, scan.findings, activeFindings, {
          alwaysShowLine: true,
        })
        const docDetail = docPreviews
          ? ` — ${docPreviews.split('\n').map((l) => l.replace(/^•\s*/, '')).join(' | ')}. `
          : ` (${summary}). `
        return {
          drop: `Lacuna blocked your prompt with ${docTarget} before inference${docDetail}Remove or redact the secret from the file before attaching it.`,
        }
      }
    }

    return next(nextPromptText !== text ? { ...e, text: nextPromptText } : e)
  }).catch(async ($, e, next) => {
    if (next.called) return next(e)
    return {
      drop: `Lacuna prompt guard failed closed (${next.error.kind}), so your prompt was not sent.`,
    }
  })

  // 2b. Guard @file mentions, IDE edited text files, memory/instructions, and hook/plugin text attachments
  on('prompt.attachment', async ($, e, next) => {
    if (!state.enabled || !shouldScanAttachment(e)) {
      return next(e)
    }

    const text = e.text
    const bin = await ensureBinary($, state)
    if (!bin) return next(e)

    stats.attachmentsScanned += 1
    const scanMode =
      state.mode === 'block' ||
      (state.mode === 'ask' && !state.isInteractive && state.headlessAction === 'block')
        ? 'block'
        : 'redact'
    let scan = await scanWithLacuna($, bin, text, state.worker, scanMode)
    let { activeFindings, shouldAct } = filterSessionAllowed(scan, allowedHashes)
    if (!shouldAct && scanMode === 'block' && scan.action !== 'allow' && text.length > 1500) {
      scan = await scanWithLacuna($, bin, text, state.worker, 'redact')
      ;({ activeFindings, shouldAct } = filterSessionAllowed(scan, allowedHashes))
    }
    if (!shouldAct) return next(e)

    stats.secretsDetected += Math.max(1, activeFindings.length)
    const summary = summarizeFindings(activeFindings)
    const targetDesc = describeAttachmentTarget(e)
    const previewOpts = { alwaysShowLine: true }
    const hasSpansToRedact = scan.sanitizedText !== text

    let decision = state.mode
    if (state.mode === 'ask') {
      if (!state.isInteractive) {
        decision = state.headlessAction
      } else {
        const choices = hasSpansToRedact
          ? [OPT_REDACT_CONTINUE, OPT_WITHHOLD, OPT_FALSE_POSITIVE]
          : [OPT_WITHHOLD, OPT_FALSE_POSITIVE]
        let answer = OPT_WITHHOLD
        try {
          answer = await $.ui.ask(
            buildAskQuestion(targetDesc, activeFindings, text, scan.findings, previewOpts),
            {
              header: 'Lacuna',
              options: choices,
            },
          )
        } catch {
          answer = OPT_WITHHOLD
        }

        if (answer === OPT_REDACT_CONTINUE && hasSpansToRedact) {
          decision = 'redact'
        } else if (answer === OPT_FALSE_POSITIVE) {
          decision = 'allow'
        } else {
          decision = 'block'
        }
      }
    }

    if (decision === 'allow') {
      rememberAllowedFindings(activeFindings, allowedHashes)
      stats.falsePositivesAllowed += 1
      $.ui.log(`Allowed ${targetDesc} as false positive (${summary})`)
      return next(e)
    }

    if (decision === 'redact' && hasSpansToRedact) {
      stats.redacted += 1
      $.ui.toast(`Redacted secret in ${targetDesc} before inference (${summary})`)
      return next({ ...e, text: scan.sanitizedText })
    }

    stats.blocked += 1
    $.ui.toast(`Withheld ${targetDesc} before inference (${summary})`)
    return { text: null }
  }).catch(async ($, e, next) => {
    if (next.called) return next(e)
    return { text: null }
  })

  // 3. Guard tool outputs (Read, Bash, Grep, WebFetch, MCP tools) BEFORE they reach Claude
  on('tool.call', async ($, e, next) => {
    // Never intercept AskUserQuestion (used by $.ui.ask itself)
    if (!state.enabled || !state.guardToolOutputs || e.tool === 'AskUserQuestion') {
      return next(e)
    }

    const out = await next(e)
    if (!out || out.deny) return out

    const outputText = extractToolOutputText(out)
    if (outputText.trim().length < MIN_SCAN_LENGTH) return out

    const bin = await ensureBinary($, state)
    if (!bin) return out

    stats.toolsScanned += 1
    const scanMode =
      state.mode === 'block' ||
      (state.mode === 'ask' && !state.isInteractive && state.headlessAction === 'block')
        ? 'block'
        : 'redact'
    const shellCtx = extractShellContext(e)
    let scan = await scanWithLacuna($, bin, outputText, state.worker, scanMode, shellCtx)
    let { activeFindings, shouldAct } = filterSessionAllowed(scan, allowedHashes)
    if (!shouldAct && scanMode === 'block' && scan.action !== 'allow' && outputText.length > 1500) {
      scan = await scanWithLacuna($, bin, outputText, state.worker, 'redact', shellCtx)
      ;({ activeFindings, shouldAct } = filterSessionAllowed(scan, allowedHashes))
    }
    if (!shouldAct) return out

    stats.secretsDetected += Math.max(1, activeFindings.length)
    const summary = summarizeFindings(activeFindings)
    const targetDesc = await describeToolTarget(e, $, bin, state.worker)
    const baseLine = extractReadLineOffset(e)
    const previewOpts = { baseLine, alwaysShowLine: true }
    const hasSpansToRedact = scan.sanitizedText !== outputText

    let decision = state.mode
    if (state.mode === 'ask') {
      if (!state.isInteractive) {
        decision = state.headlessAction
      } else {
        const choices = hasSpansToRedact
          ? [OPT_REDACT_CONTINUE, OPT_WITHHOLD, OPT_FALSE_POSITIVE]
          : [OPT_WITHHOLD, OPT_FALSE_POSITIVE]
        let answer = OPT_WITHHOLD
        try {
          answer = await $.ui.ask(
            buildAskQuestion(targetDesc, activeFindings, outputText, scan.findings, previewOpts),
            {
              header: 'Lacuna',
              options: choices,
            },
          )
        } catch {
          answer = OPT_WITHHOLD
        }

        if (answer === OPT_REDACT_CONTINUE && hasSpansToRedact) {
          decision = 'redact'
        } else if (answer === OPT_FALSE_POSITIVE) {
          decision = 'allow'
        } else {
          decision = 'block'
        }
      }
    }

    if (decision === 'allow') {
      rememberAllowedFindings(activeFindings, allowedHashes)
      stats.falsePositivesAllowed += 1
      $.ui.log(`Allowed ${targetDesc} as false positive (${summary})`)
      return out
    }

    if (decision === 'redact' && hasSpansToRedact) {
      if (out.isError) {
        stats.redacted += 1
        $.ui.toast(`Redacted secret in ${targetDesc} before inference (${summary})`)
        return {
          deny: `Redacted error from ${targetDesc}:\n${scan.sanitizedText}`,
        }
      }
      const redacted = await redactToolOutput(
        $,
        bin,
        out,
        scan,
        outputText,
        allowedHashes,
        state.worker,
        shellCtx,
      )
      if (redacted.changed) {
        stats.redacted += 1
        $.ui.toast(`Redacted secret in ${targetDesc} before inference (${summary})`)
        const updated = { result: redacted.result }
        if (redacted.content) updated.content = redacted.content
        return updated
      }
      // Could not safely rewrite structured output -> fail closed rather than leaking
      stats.blocked += 1
      return {
        deny: `Lacuna detected a secret in ${targetDesc} (${summary}) and withheld the output because it could not be safely redacted in place.`,
      }
    }

    stats.blocked += 1
    const toolPreviews = formatFindingPreviews(outputText, scan.findings, activeFindings, previewOpts)
    const toolDetail = toolPreviews
      ? ` — ${toolPreviews.split('\n').map((l) => l.replace(/^•\s*/, '')).join(' | ')}.`
      : ` (${summary}).`
    return {
      deny: `Lacuna withheld ${targetDesc} before inference${toolDetail}`,
    }
  }).catch(async ($, e, next) => {
    if (next.called) {
      return {
        deny: `Lacuna tool-output guard failed closed (${next.error.kind}), so the output was withheld before inference.`,
      }
    }
    return {
      deny: `Lacuna tool guard failed closed (${next.error.kind}).`,
    }
  })

  // 4. `/lacuna` slash command (display-only: never sent to the inference provider)
  on('command.run', { command: 'lacuna' }, async ($, e) => {
    const rawArgs = (e.args || '').trim()
    const parts = rawArgs ? rawArgs.split(/\s+/) : ['status']
    const cmd = parts[0].toLowerCase()

    if (cmd === 'on' || cmd === 'enable') {
      state.enabled = true
      return { text: `Lacuna guard enabled (mode: ${state.mode}).`, isTextDisplayOnly: true }
    }
    if (cmd === 'off' || cmd === 'disable') {
      state.enabled = false
      return { text: 'Lacuna guard paused for this session. Run /lacuna on to resume.', isTextDisplayOnly: true }
    }
    if (cmd === 'mode') {
      const nextMode = (parts[1] || '').toLowerCase()
      if (!VALID_MODES.has(nextMode)) {
        return { text: 'Usage: /lacuna mode <ask|redact|block>', isTextDisplayOnly: true }
      }
      state.mode = nextMode
      return { text: `Lacuna mode set to "${state.mode}" for this session.`, isTextDisplayOnly: true }
    }
    if (cmd === 'reset') {
      const n = allowedHashes.size
      allowedHashes.clear()
      return { text: `Cleared ${n} session false-positive allowance(s).`, isTextDisplayOnly: true }
    }
    if (cmd === 'status' || cmd === '') {
      const bin = await ensureBinary($, state)
      const binLine = bin ? `${state.resolvedVersion} (${bin})` : `NOT FOUND — install via: ${INSTALL_CMD}`
      return {
        text: [
          `Lacuna pre-inference guard: ${state.enabled ? 'enabled' : 'paused'}`,
          `  Mode: ${state.mode} (headless fallback: ${state.headlessAction})`,
          `  Tool outputs guarded: ${state.guardToolOutputs ? 'yes' : 'no'}`,
          `  Binary: ${binLine}`,
          `  Engine: ${formatEngineStatus(state.worker)}`,
          `  Session stats: ${stats.promptsScanned} prompts, ${stats.toolsScanned} tools${stats.attachmentsScanned > 0 ? `, ${stats.attachmentsScanned} attachments` : ''} scanned · ${stats.secretsDetected} detected (${stats.redacted} redacted, ${stats.blocked} withheld, ${stats.falsePositivesAllowed} FP allowed)`,
          `  Session FP allowlist: ${allowedHashes.size} sha256 hash(es)`,
        ].join('\n'),
        isTextDisplayOnly: true,
      }
    }

    return {
      text: 'Usage: /lacuna [status | mode ask|redact|block | on | off | reset]',
      isTextDisplayOnly: true,
    }
  })
}
