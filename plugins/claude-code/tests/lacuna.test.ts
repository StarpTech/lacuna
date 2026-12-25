import { expect, test } from 'claude-code/testing'

function makeScanPayload(lacunaJson: unknown, text: string) {
  if (typeof lacunaJson === 'function') {
    return (lacunaJson as (s: string) => Record<string, unknown>)(text)
  }
  return (
    lacunaJson ?? {
      source: '<stdin>',
      action: 'allow',
      sanitized_text: text,
      latency_ms: 9.2,
      findings: [],
      redaction_count: 0,
    }
  )
}

function stubBase(
  on: any,
  {
    lacunaJson,
    askAnswer = 'Redact & send',
    warmSupported = true,
    legacyBinaryNoServe = false,
    toolCallHandler,
  }: {
    lacunaJson?: unknown
    askAnswer?: string | Error
    warmSupported?: boolean
    legacyBinaryNoServe?: boolean
    toolCallHandler?: ($: any, e: any, askedQuestions: string[]) => any
  } = {},
) {
  const logs: string[] = []
  const toasts: string[] = []
  const askedQuestions: string[] = []
  const metrics = {
    openCount: 0,
    sendCount: 0,
    closeCount: 0,
    oneShotScanCount: 0,
    sentModes: [] as string[],
    sentContexts: [] as Array<string | undefined>,
  }

  let nextPid = 42000
  const queues = new Map<unknown, Array<{ stream: 'stdout'; text: string } | { exit: { code: number; signal: null } }>>()

  function ensureQueue(key: unknown) {
    let q = queues.get(key)
    if (!q) {
      q = legacyBinaryNoServe
        ? [{ exit: { code: 2, signal: null } }]
        : [{ stream: 'stdout', text: '{"ready":true,"version":"1.1.2"}\n' }]
      queues.set(key, q)
    }
    return q
  }

  on('session.start', () => ({ cwd: '/work' }))
  on('session.end', () => ({ sessionId: 'test-session' }))
  on('command.register', () => ({ value: undefined }))
  on('env.get', () => ({ value: '/Users/dev' }))
  on('ui.log', ($: any, e: any) => {
    logs.push(e.text)
    return { value: undefined }
  })
  on('ui.toast', ($: any, e: any) => {
    toasts.push(e.text)
    return { value: undefined }
  })
  on('ui.status', () => ({ value: undefined }))

  on('process.open', () => {
    metrics.openCount += 1
    if (!warmSupported) {
      return { deny: 'process.open unavailable' }
    }
    nextPid += 1
    return { value: { pid: nextPid } }
  })

  on('process.send', ($: any, e: any) => {
    metrics.sendCount += 1
    const q = ensureQueue(e.token)
    const req = JSON.parse(e.text.trim())
    metrics.sentModes.push(String(req.mode ?? ''))
    metrics.sentContexts.push(typeof req.context === 'string' ? req.context : undefined)
    const payload = makeScanPayload(lacunaJson, req.text ?? '') as Record<string, unknown>
    q.push({ stream: 'stdout', text: JSON.stringify({ id: req.id, ...payload }) + '\n' })
    return { value: undefined }
  })

  on('process.read', ($: any, e: any) => {
    const q = ensureQueue(e.token)
    const piece = q.length > 0 ? q.shift() : { exit: { code: 0, signal: null } }
    return { value: piece }
  })

  on('process.close', ($: any, e: any) => {
    metrics.closeCount += 1
    queues.delete(e.token)
    return { value: undefined }
  })
  on('process.end', () => ({ value: undefined }))

  on('process.run', ($: any, e: any) => {
    if (e.argv.includes('--version')) {
      return { value: { exitCode: 0, stdout: 'lacuna 1.1.2\n', stderr: '' } }
    }
    metrics.oneShotScanCount += 1
    const stdin = e.init?.stdin ?? ''
    const payload = makeScanPayload(lacunaJson, stdin)
    return {
      value: {
        exitCode: 0,
        stdout: JSON.stringify(payload),
        stderr: '',
      },
    }
  })

  on('tool.call', ($: any, e: any) => {
    if (toolCallHandler) {
      return toolCallHandler($, e, askedQuestions)
    }
    if (e.tool === 'AskUserQuestion') {
      const q = e.questions?.[0]?.question ?? ''
      askedQuestions.push(q)
      if (askAnswer instanceof Error) {
        return { deny: askAnswer.message }
      }
      return { result: { answers: { [q]: askAnswer } } }
    }
    return { result: { stdout: 'clean output', stderr: '' }, text: 'clean output' }
  })

  return { logs, toasts, askedQuestions, metrics }
}

test('clean prompt passes through without asking the user', async ($, on) => {
  const { askedQuestions, metrics } = stubBase(on)
  on('prompt.submit', ($, e) => ({ text: e.text }))

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  const res = await $.prompt.submit({ text: 'Explain how linear-chain CRF decoding works.' })

  expect(res.text).toBe('Explain how linear-chain CRF decoding works.')
  expect(askedQuestions).toHaveLength(0)
  expect(metrics.openCount).toBe(1)
  expect(metrics.oneShotScanCount).toBe(0)
})

test('prompt with secret asks in editor and redacts in place when user picks Redact & send', async ($, on) => {
  const { askedQuestions, toasts } = stubBase(on, {
    askAnswer: 'Redact & send',
    lacunaJson: {
      source: '<stdin>',
      action: 'redact',
      sanitized_text: 'Check login with password "<REDACTED_GENERIC_PASSWORD_SECRET_1>"',
      latency_ms: 10.4,
      findings: [
        {
          label: 'GENERIC_PASSWORD_SECRET',
          severity: 'high',
          start: 27,
          end: 34,
          confidence: 0.99,
          source: 'onnx_crf',
          encoding: 'raw',
          secret_sha256_prefix: 'f52fbd32b2b3b86f',
        },
      ],
      redaction_count: 1,
    },
  })
  on('prompt.submit', ($, e) => ({ text: e.text }))

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  const res = await $.prompt.submit({ text: 'Check login with password "hunter2"' })

  expect(askedQuestions).toHaveLength(1)
  expect(askedQuestions[0]).toContain('generic password secret')
  expect(askedQuestions[0]).not.toContain('sha256:')
  expect(askedQuestions[0]).not.toContain('hunter2')
  expect(res.text).toBe('Check login with password "<REDACTED_GENERIC_PASSWORD_SECRET_1>"')
  expect(toasts.length).toBeGreaterThan(0)
})

test('false positive approval sends original prompt and remembers SHA-256 hash for the session', async ($, on) => {
  const { askedQuestions } = stubBase(on, {
    askAnswer: 'Continue (false positive)',
    lacunaJson: {
      source: '<stdin>',
      action: 'redact',
      sanitized_text: 'Token is <REDACTED_GENERIC_PASSWORD_SECRET_1>',
      latency_ms: 8.8,
      findings: [
        {
          label: 'GENERIC_PASSWORD_SECRET',
          severity: 'high',
          start: 9,
          end: 21,
          confidence: 0.62,
          source: 'onnx_crf',
          encoding: 'raw',
          secret_sha256_prefix: 'deadbeef12345678',
        },
      ],
      redaction_count: 1,
    },
  })
  on('prompt.submit', ($, e) => ({ text: e.text }))

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  const first = await $.prompt.submit({ text: 'Token is NotActually1' })
  const second = await $.prompt.submit({ text: 'Token is NotActually1' })

  expect(first.text).toBe('Token is NotActually1')
  expect(second.text).toBe('Token is NotActually1')
  expect(askedQuestions).toHaveLength(1)
})

test('user picking Cancel drops the prompt before inference', async ($, on) => {
  stubBase(on, {
    askAnswer: 'Cancel',
    lacunaJson: {
      source: '<stdin>',
      action: 'redact',
      sanitized_text: 'DB_PASS=<REDACTED_GENERIC_PASSWORD_SECRET_1>',
      latency_ms: 9.1,
      findings: [
        {
          label: 'GENERIC_PASSWORD_SECRET',
          severity: 'high',
          start: 8,
          end: 22,
          confidence: 0.99,
          source: 'onnx_crf',
          encoding: 'raw',
          secret_sha256_prefix: '1122334455667788',
        },
      ],
      redaction_count: 1,
    },
  })
  on('prompt.submit', ($, e) => ({ text: e.text }))

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  const res = await $.prompt.submit({ text: 'DB_PASS=SuperSecret99!' })

  expect(res.drop).toContain('Lacuna blocked your prompt')
  expect(res.drop).not.toContain('SuperSecret99!')
})

test('tool output with secret asks user and redacts structured Bash output on Redact & continue', async ($, on) => {
  const { askedQuestions, metrics } = stubBase(on, {
    lacunaJson: (stdin: string) => {
      if (stdin.includes('Velvet!Prod99')) {
        return {
          source: '<stdin>',
          action: 'redact',
          sanitized_text: stdin.replace('Velvet!Prod99', '<REDACTED_GENERIC_PASSWORD_SECRET_1>'),
          latency_ms: 11.2,
          findings: [
            {
              label: 'GENERIC_PASSWORD_SECRET',
              severity: 'high',
              start: 8,
              end: 21,
              confidence: 0.99,
              source: 'onnx_crf',
              encoding: 'raw',
              secret_sha256_prefix: 'aabbccdd11223344',
            },
          ],
          redaction_count: 1,
        }
      }
      return {
        source: '<stdin>',
        action: 'allow',
        sanitized_text: stdin,
        latency_ms: 6.0,
        findings: [],
        redaction_count: 0,
      }
    },
    toolCallHandler: ($, e, asked) => {
      if (e.tool === 'AskUserQuestion') {
        const q = e.questions?.[0]?.question ?? ''
        asked.push(q)
        return { result: { answers: { [q]: 'Redact & continue' } } }
      }
      return {
        result: { stdout: 'DB_PASS=Velvet!Prod99\nPORT=3000\n', stderr: '' },
        text: 'DB_PASS=Velvet!Prod99\nPORT=3000\n',
      }
    },
  })

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  const out = await $.tool.call({ tool: 'Bash', command: 'env' })

  expect(askedQuestions).toHaveLength(1)
  expect(askedQuestions[0]).toContain('Bash (env)')
  expect(askedQuestions[0]).not.toContain('sha256:')
  expect(askedQuestions[0]).not.toContain('Velvet!Prod99')
  expect(out.result).toEqual({
    stdout: 'DB_PASS=<REDACTED_GENERIC_PASSWORD_SECRET_1>\nPORT=3000\n',
    stderr: '',
  })
  // Reused initialScan for matching stdout leaf -> only 1 warm scan total!
  expect(metrics.sendCount).toBe(1)
  expect(metrics.oneShotScanCount).toBe(0)
})

test('tool output withheld cleanly when user picks Withhold from Claude', async ($, on) => {
  stubBase(on, {
    lacunaJson: {
      source: '<stdin>',
      action: 'redact',
      sanitized_text: 'DATABASE_URL=<REDACTED_DB_CONNECTION_URI_1>',
      latency_ms: 12.1,
      findings: [
        {
          label: 'DB_CONNECTION_URI',
          severity: 'critical',
          start: 13,
          end: 58,
          confidence: 1.0,
          source: 'onnx_crf',
          encoding: 'raw',
          secret_sha256_prefix: '9988776655443322',
        },
      ],
      redaction_count: 1,
    },
    toolCallHandler: ($, e) => {
      if (e.tool === 'AskUserQuestion') {
        const q = e.questions?.[0]?.question ?? ''
        return { result: { answers: { [q]: 'Withhold from Claude' } } }
      }
      return {
        result: {
          type: 'text',
          file: { filePath: '/work/.env', content: 'DATABASE_URL=postgres://app:Secret99@db/prod' },
        },
        text: 'DATABASE_URL=postgres://app:Secret99@db/prod',
      }
    },
  })

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  const out = await $.tool.call({ tool: 'Read', file_path: '/Users/dev/app/deploy/prod/.env' })

  expect(out.deny).toContain('Read (deploy/prod/.env)')
  expect(out.deny).toContain('db connection uri')
  expect(out.deny).not.toContain('sha256:')
  expect(out.deny).not.toContain('Secret99')
})

test('/lacuna command shows warm worker status and switches modes live', async ($, on) => {
  stubBase(on)
  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })

  const status = await $.command.run({ command: 'lacuna', args: 'status' })
  expect(status.text).toContain('Mode: ask')
  expect(status.text).toContain('warm worker')
  expect(status.isTextDisplayOnly).toBe(true)

  const switched = await $.command.run({ command: 'lacuna', args: 'mode redact' })
  expect(switched.text).toContain('"redact"')

  const off = await $.command.run({ command: 'lacuna', args: 'off' })
  expect(off.text).toContain('paused')
})

test('headless claude -p defaults to blocking without calling $.ui.ask', async ($, on) => {
  const { askedQuestions } = stubBase(on, {
    lacunaJson: {
      source: '<stdin>',
      action: 'redact',
      sanitized_text: 'TOKEN=<REDACTED_API_KEY_1>',
      latency_ms: 8.4,
      findings: [
        {
          label: 'API_KEY',
          severity: 'high',
          start: 6,
          end: 24,
          confidence: 0.99,
          source: 'onnx_crf',
          encoding: 'raw',
          secret_sha256_prefix: 'abc1234567890def',
        },
      ],
      redaction_count: 1,
    },
  })
  on('prompt.submit', ($, e) => ({ text: e.text }))

  await $.session.start({ surface: 'terminal', isInteractive: false, cwd: '/work' })
  const res = await $.prompt.submit({ text: 'TOKEN=example_secret_1234' })

  expect(askedQuestions).toHaveLength(0)
  expect(res.drop).toContain('Lacuna blocked your prompt')
  expect(res.drop).not.toContain('example_secret_1234')
})

test(
  'headless_action=redact automatically redacts in non-interactive runs without asking',
  { options: { headless_action: 'redact' } },
  async ($, on) => {
    const { askedQuestions } = stubBase(on, {
      lacunaJson: {
        source: '<stdin>',
        action: 'redact',
        sanitized_text: 'TOKEN=<REDACTED_API_KEY_1>',
        latency_ms: 8.1,
        findings: [
          {
            label: 'API_KEY',
            severity: 'high',
            start: 6,
            end: 24,
            confidence: 0.99,
            source: 'onnx_crf',
            encoding: 'raw',
            secret_sha256_prefix: '1234567890abcdef',
          },
        ],
        redaction_count: 1,
      },
    })
    on('prompt.submit', ($, e) => ({ text: e.text }))

    await $.session.start({ surface: 'terminal', isInteractive: false, cwd: '/work' })
    const res = await $.prompt.submit({ text: 'TOKEN=example_secret_5678' })

    expect(askedQuestions).toHaveLength(0)
    expect(res.text).toBe('TOKEN=<REDACTED_API_KEY_1>')
  },
)

test('rubric-only detection with zero spans omits Redact option and fails safe on Cancel', async ($, on) => {
  let capturedOptions: string[] = []
  stubBase(on, {
    lacunaJson: (stdin: string) => ({
      source: '<stdin>',
      action: 'block',
      sanitized_text: stdin,
      latency_ms: 9.0,
      findings: [],
      redaction_count: 0,
    }),
    toolCallHandler: ($, e) => {
      if (e.tool === 'AskUserQuestion') {
        const first = e.questions?.[0]
        capturedOptions = (first?.options ?? []).map((o: { label?: string } | string) =>
          typeof o === 'string' ? o : o.label ?? '',
        )
        return { result: { answers: { [first?.question ?? '']: 'Cancel' } } }
      }
      return { result: {}, text: '' }
    },
  })
  on('prompt.submit', ($, e) => ({ text: e.text }))

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  const res = await $.prompt.submit({ text: 'Here is a suspicious blob without localized span' })

  expect(capturedOptions).not.toContain('Redact & send')
  expect(capturedOptions).toContain('Cancel')
  expect(capturedOptions).toContain('Continue (false positive)')
  expect(res.drop).toContain('Lacuna blocked your prompt')
})

test('errored tool output with secret in stderr redacts via deny without leaking secret', async ($, on) => {
  stubBase(on, {
    lacunaJson: {
      source: '<stdin>',
      action: 'redact',
      sanitized_text: 'curl: (22) Authorization: Bearer <REDACTED_BEARER_TOKEN_1>',
      latency_ms: 10.1,
      findings: [
        {
          label: 'BEARER_TOKEN',
          severity: 'critical',
          start: 33,
          end: 65,
          confidence: 0.99,
          source: 'onnx_crf',
          encoding: 'raw',
          secret_sha256_prefix: 'cafe0123456789ab',
        },
      ],
      redaction_count: 1,
    },
    toolCallHandler: ($, e) => {
      if (e.tool === 'AskUserQuestion') {
        const q = e.questions?.[0]?.question ?? ''
        return { result: { answers: { [q]: 'Redact & continue' } } }
      }
      return {
        isError: true,
        result: 'curl: (22) Authorization: Bearer demo_err_secret_9876543210',
        text: 'curl: (22) Authorization: Bearer demo_err_secret_9876543210',
      }
    },
  })

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  const out = await $.tool.call({ tool: 'Bash', command: 'curl -v https://api.example.com' })

  expect(out.deny).toContain('<REDACTED_BEARER_TOKEN_1>')
  expect(out.deny).not.toContain('demo_err_secret_9876543210')
})

test('prompt and tool guards fail closed when lacuna process errors', async ($, on) => {
  on('session.start', () => ({ cwd: '/work' }))
  on('session.end', () => ({ sessionId: 'test-session' }))
  on('command.register', () => ({ value: undefined }))
  on('env.get', () => ({ value: '/Users/dev' }))
  on('ui.log', () => ({ value: undefined }))
  on('ui.toast', () => ({ value: undefined }))
  on('ui.status', () => ({ value: undefined }))
  on('process.open', () => ({ deny: 'process.open unavailable' }))
  on('process.run', ($, e) => {
    if (e.argv.includes('--version')) {
      return { value: { exitCode: 0, stdout: 'lacuna 1.1.2\n', stderr: '' } }
    }
    return { value: { exitCode: 2, stdout: '', stderr: 'model file corrupted' } }
  })
  on('tool.call', () => ({
    result: { stdout: 'some long command output to scan', stderr: '' },
    text: 'some long command output to scan',
  }))
  on('prompt.submit', ($, e) => ({ text: e.text }))

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })

  const promptRes = await $.prompt.submit({ text: 'Check this secret payload' })
  expect(promptRes.drop).toContain('failed closed')

  const toolRes = await $.tool.call({ tool: 'Bash', command: 'cat .env' })
  expect(toolRes.deny).toContain('failed closed')
})

test('/lacuna reset clears session false-positive allowlist', async ($, on) => {
  const { askedQuestions } = stubBase(on, {
    askAnswer: 'Continue (false positive)',
    lacunaJson: {
      source: '<stdin>',
      action: 'redact',
      sanitized_text: 'Key=<REDACTED_GENERIC_PASSWORD_SECRET_1>',
      latency_ms: 7.5,
      findings: [
        {
          label: 'GENERIC_PASSWORD_SECRET',
          severity: 'high',
          start: 4,
          end: 18,
          confidence: 0.65,
          source: 'onnx_crf',
          encoding: 'raw',
          secret_sha256_prefix: 'feedfacecafebeef',
        },
      ],
      redaction_count: 1,
    },
  })
  on('prompt.submit', ($, e) => ({ text: e.text }))

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  await $.prompt.submit({ text: 'Key=DemoFpValue123' })
  expect(askedQuestions).toHaveLength(1)

  await $.prompt.submit({ text: 'Key=DemoFpValue123' })
  expect(askedQuestions).toHaveLength(1)

  const reset = await $.command.run({ command: 'lacuna', args: 'reset' })
  expect(reset.text).toContain('Cleared 1')
  expect(reset.isTextDisplayOnly).toBe(true)

  await $.prompt.submit({ text: 'Key=DemoFpValue123' })
  expect(askedQuestions).toHaveLength(2)
})

test('warm worker stays open once across prompts and tool calls, and closes cleanly on session.end', async ($, on) => {
  const { metrics } = stubBase(on)
  on('prompt.submit', ($, e) => ({ text: e.text }))

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  await $.prompt.submit({ text: 'First clean user message' })
  await $.tool.call({ tool: 'Read', file_path: '/work/app.ts' })
  await $.prompt.submit({ text: 'Second clean user message' })
  await $.tool.call({ tool: 'Bash', command: 'ls -la' })

  const status = await $.command.run({ command: 'lacuna', args: 'status' })
  expect(status.text).toContain('warm worker ready')
  expect(status.text).toContain('4 scan(s)')

  expect(metrics.openCount).toBe(1)
  expect(metrics.sendCount).toBe(4)
  expect(metrics.oneShotScanCount).toBe(0)

  await $.session.end({ reason: 'other' })
  expect(metrics.closeCount).toBe(1)
})

test('falls back seamlessly to one-shot $.process.run when older lacuna binary lacks --serve', async ($, on) => {
  const { metrics } = stubBase(on, {
    legacyBinaryNoServe: true,
    askAnswer: 'Redact & send',
    lacunaJson: {
      source: '<stdin>',
      action: 'redact',
      sanitized_text: 'pw=<REDACTED_GENERIC_PASSWORD_SECRET_1>',
      latency_ms: 9.5,
      findings: [
        {
          label: 'GENERIC_PASSWORD_SECRET',
          severity: 'high',
          start: 3,
          end: 15,
          confidence: 0.99,
          source: 'onnx_crf',
          encoding: 'raw',
          secret_sha256_prefix: '0123456789abcdef',
        },
      ],
      redaction_count: 1,
    },
  })
  on('prompt.submit', ($, e) => ({ text: e.text }))

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  const res = await $.prompt.submit({ text: 'pw=LegacySecret9' })

  expect(res.text).toBe('pw=<REDACTED_GENERIC_PASSWORD_SECRET_1>')
  expect(metrics.openCount).toBe(1)
  expect(metrics.oneShotScanCount).toBe(1)

  const status = await $.command.run({ command: 'lacuna', args: 'status' })
  expect(status.text).toContain('one-shot fallback')
})

test('warm worker transparently respawns once if child crashes mid-session', async ($, on) => {
  let openCount = 0
  let sendCount = 0
  const queues = new Map<unknown, Array<{ stream: 'stdout'; text: string } | { exit: { code: number; signal: null } }>>()

  function ensureQ(tok: unknown) {
    let q = queues.get(tok)
    if (!q) {
      q = [{ stream: 'stdout', text: '{"ready":true,"version":"1.1.2"}\n' }]
      queues.set(tok, q)
    }
    return q
  }

  on('session.start', () => ({ cwd: '/work' }))
  on('session.end', () => ({ sessionId: 'test-session' }))
  on('command.register', () => ({ value: undefined }))
  on('env.get', () => ({ value: '/Users/dev' }))
  on('ui.log', () => ({ value: undefined }))
  on('ui.toast', () => ({ value: undefined }))
  on('ui.status', () => ({ value: undefined }))
  on('process.run', ($, e) => {
    if (e.argv.includes('--version')) {
      return { value: { exitCode: 0, stdout: 'lacuna 1.1.2\n', stderr: '' } }
    }
    throw new Error('should not fall back to one-shot when respawn succeeds')
  })
  on('process.open', () => {
    openCount += 1
    return { value: { pid: 50000 + openCount } }
  })
  on('process.send', ($, e) => {
    sendCount += 1
    const q = ensureQ(e.token)
    if (sendCount === 2) {
      q.push({ exit: { code: 137, signal: null } })
    } else {
      const req = JSON.parse(e.text.trim())
      q.push({
        stream: 'stdout',
        text:
          JSON.stringify({
            id: req.id,
            action: 'allow',
            sanitized_text: req.text,
            latency_ms: 6.4,
            findings: [],
            redaction_count: 0,
          }) + '\n',
      })
    }
    return { value: undefined }
  })
  on('process.read', ($, e) => {
    const q = ensureQ(e.token)
    return { value: q.length > 0 ? q.shift() : { exit: { code: 0, signal: null } } }
  })
  on('process.close', ($, e) => {
    queues.delete(e.token)
    return { value: undefined }
  })
  on('process.end', () => ({ value: undefined }))
  on('prompt.submit', ($, e) => ({ text: e.text }))

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  const r1 = await $.prompt.submit({ text: 'First clean prompt' })
  expect(r1.text).toBe('First clean prompt')
  expect(openCount).toBe(1)

  const r2 = await $.prompt.submit({ text: 'Second clean prompt after crash' })
  expect(r2.text).toBe('Second clean prompt after crash')
  expect(openCount).toBe(2)
})

test('dialog and block messages identify exact line & safe redacted context with zero raw secret leakage even with two secrets on one line', async ($, on) => {
  const doc = 'HOST=db.internal\nDB_PASS=FirstSecret11! API_KEY=SecondSecret22!\nPORT=5432\n'
  const idx1 = doc.indexOf('FirstSecret11!')
  const idx2 = doc.indexOf('SecondSecret22!')

  const { askedQuestions } = stubBase(on, {
    lacunaJson: {
      source: '<stdin>',
      action: 'redact',
      sanitized_text:
        'HOST=db.internal\nDB_PASS=<REDACTED_GENERIC_PASSWORD_SECRET_1> API_KEY=<REDACTED_API_KEY_2>\nPORT=5432\n',
      latency_ms: 8.2,
      findings: [
        {
          label: 'GENERIC_PASSWORD_SECRET',
          severity: 'high',
          start: idx1,
          end: idx1 + 'FirstSecret11!'.length,
          confidence: 0.99,
          source: 'onnx_crf',
          encoding: 'raw',
          secret_sha256_prefix: '11111111aaaaaaaa',
        },
        {
          label: 'API_KEY',
          severity: 'high',
          start: idx2,
          end: idx2 + 'SecondSecret22!'.length,
          confidence: 0.99,
          source: 'onnx_crf',
          encoding: 'raw',
          secret_sha256_prefix: '22222222bbbbbbbb',
        },
      ],
      redaction_count: 2,
    },
    toolCallHandler: ($, e, asked) => {
      if (e.tool === 'AskUserQuestion') {
        const q = e.questions?.[0]?.question ?? ''
        asked.push(q)
        return { result: { answers: { [q]: 'Withhold from Claude' } } }
      }
      return {
        result: { type: 'text', file: { filePath: '/work/.env', content: doc } },
        text: doc,
      }
    },
  })

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  const out = await $.tool.call({ tool: 'Read', file_path: '/work/.env' })

  expect(askedQuestions).toHaveLength(1)
  expect(askedQuestions[0]).toContain('Line 2')
  expect(askedQuestions[0]).toContain('DB_PASS=<REDACTED>')
  expect(askedQuestions[0]).toContain('API_KEY=<REDACTED>')
  expect(askedQuestions[0]).toContain('14 chars')
  expect(askedQuestions[0]).not.toContain('sha256:')
  expect(askedQuestions[0]).not.toContain('FirstSecret11!')
  expect(askedQuestions[0]).not.toContain('SecondSecret22!')

  expect(out.deny).toContain('Line 2')
  expect(out.deny).toContain('DB_PASS=<REDACTED>')
  expect(out.deny).not.toContain('sha256:')
  expect(out.deny).not.toContain('FirstSecret11!')
  expect(out.deny).not.toContain('SecondSecret22!')
})

test('tool context shows offset-adjusted lines, preceding line for bare values, and sanitizes secrets inside Bash commands', async ($, on) => {
  const doc = '"commit_hashes": [\n  "BareSecretValue99!"\n]\n'
  const idx = doc.indexOf('BareSecretValue99!')

  const { askedQuestions } = stubBase(on, {
    lacunaJson: (stdin: string) => {
      if (stdin.includes('BareSecretValue99!')) {
        return {
          source: '<stdin>',
          action: 'redact',
          sanitized_text: stdin.replace('BareSecretValue99!', '<REDACTED_API_KEY_1>'),
          latency_ms: 8.0,
          findings: [
            {
              label: 'API_KEY',
              severity: 'high',
              start: idx,
              end: idx + 'BareSecretValue99!'.length,
              confidence: 0.99,
              source: 'onnx_crf',
              encoding: 'raw',
              secret_sha256_prefix: 'aaaaaaaaaaaaaaaa',
            },
          ],
          redaction_count: 1,
        }
      }
      if (stdin.includes('CmdSecret77!')) {
        return {
          source: '<stdin>',
          action: 'redact',
          sanitized_text: stdin.replace('CmdSecret77!', '<REDACTED_GENERIC_PASSWORD_SECRET_1>'),
          latency_ms: 7.0,
          findings: [
            {
              label: 'GENERIC_PASSWORD_SECRET',
              severity: 'high',
              start: stdin.indexOf('CmdSecret77!'),
              end: stdin.indexOf('CmdSecret77!') + 'CmdSecret77!'.length,
              confidence: 0.99,
              source: 'onnx_crf',
              encoding: 'raw',
              secret_sha256_prefix: 'bbbbbbbbbbbbbbbb',
            },
          ],
          redaction_count: 1,
        }
      }
      return {
        source: '<stdin>',
        action: 'allow',
        sanitized_text: stdin,
        latency_ms: 6.0,
        findings: [],
        redaction_count: 0,
      }
    },
    toolCallHandler: ($, e, asked) => {
      if (e.tool === 'AskUserQuestion') {
        const q = e.questions?.[0]?.question ?? ''
        asked.push(q)
        return { result: { answers: { [q]: 'Withhold from Claude' } } }
      }
      return { result: { content: doc }, text: doc }
    },
  })

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  await $.tool.call({ tool: 'Read', file_path: '/repo/tests/fixtures/config.json', offset: 120 })
  await $.tool.call({ tool: 'Bash', command: 'curl -u admin:CmdSecret77! https://api.internal' })

  expect(askedQuestions).toHaveLength(2)
  // Read: relative path, offset-adjusted line 121, preceding line hint for bare secret value
  expect(askedQuestions[0]).toContain('Read (tests/fixtures/config.json)')
  expect(askedQuestions[0]).toContain('Line 121 (api key, 18 chars)')
  expect(askedQuestions[0]).toContain('(after: "commit_hashes": [)')
  expect(askedQuestions[0]).not.toContain('BareSecretValue99!')
  expect(askedQuestions[0]).not.toContain('sha256:')
  // Bash: secret inside command itself is redacted in the target label!
  expect(askedQuestions[1]).toContain('Bash (curl -u admin:<REDACTED>')
  expect(askedQuestions[1]).not.toContain('CmdSecret77!')
})

test('block mode and headless block mode send fail-fast mode=block to lacuna --serve', async ($, on) => {
  const { metrics } = stubBase(on)
  on('prompt.submit', ($, e) => ({ text: e.text }))

  // Interactive ask mode -> mode=redact
  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  await $.prompt.submit({ text: 'Clean interactive ask prompt' })
  expect(metrics.sentModes[0]).toBe('redact')

  // Switch to block mode -> mode=block (enables multi-chunk early-exit)
  await $.command.run({ command: 'lacuna', args: 'mode block' })
  await $.prompt.submit({ text: 'Clean interactive block prompt' })
  await $.tool.call({ tool: 'Read', file_path: '/work/big.log' })
  expect(metrics.sentModes[1]).toBe('block')
  expect(metrics.sentModes[2]).toBe('block')

  // Headless ask mode with default headless_action=block -> mode=block
  await $.command.run({ command: 'lacuna', args: 'mode ask' })
  await $.session.start({ surface: 'terminal', isInteractive: false, cwd: '/work' })
  await $.prompt.submit({ text: 'Clean headless block prompt' })
  expect(metrics.sentModes[3]).toBe('block')
})

test('sends 1-line shell context ONLY for Bash tool outputs (never Read, WebFetch, or prompts)', async ($, on) => {
  const { metrics } = stubBase(on)
  on('prompt.submit', ($, e) => ({ text: e.text }))

  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  await $.prompt.submit({ text: 'Run git rev-parse HEAD' })
  await $.tool.call({ tool: 'Read', file_path: '/repo/tests/fixtures/mock_example.py' })
  await $.tool.call({ tool: 'WebFetch', url: 'https://example.com/docs' })
  await $.tool.call({ tool: 'Bash', command: 'git   rev-parse HEAD\necho done' })

  expect(metrics.sentContexts).toEqual([
    undefined,
    undefined,
    undefined,
    '$ git rev-parse HEAD',
  ])
})
