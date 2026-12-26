/**
 * Lightweight zero-dependency Bun preload harness for running `plugins/claude-code/tests/lacuna.test.ts`
 * in CI without requiring the closed-source Claude Code CLI binary.
 *
 * `plugins/claude-code/tests/lacuna.test.ts` remains 100% compatible with `claude plugin test ./plugins/claude-code`.
 * Run with:
 *   bun test --preload ./tests/bun_preload.ts ./tests/lacuna.test.ts
 */
import { plugin } from 'bun'
import { expect as bunExpect, test as bunTest } from 'bun:test'
import { register } from '../hooks/register.js'

type Handler = ($: any, event: any, next: any) => any
type Entry = { filter?: Record<string, unknown>; fn: Handler; catchFn?: Handler }

function matchesFilter(filter: Record<string, unknown> | undefined, event: any): boolean {
  if (!filter) return true
  if (!event || typeof event !== 'object') return false
  for (const [k, v] of Object.entries(filter)) {
    if (event[k] !== v) return false
  }
  return true
}

function createHarness(options: Record<string, unknown> = {}) {
  const pluginHandlers = new Map<string, Entry[]>()
  const testHandlers = new Map<string, Entry[]>()
  let nextProcToken = 1

  const add = (
    map: Map<string, Entry[]>,
    event: string,
    filterOrFn: Record<string, unknown> | Handler,
    maybeFn?: Handler,
  ) => {
    const filter = typeof filterOrFn === 'function' ? undefined : filterOrFn
    const fn = typeof filterOrFn === 'function' ? filterOrFn : maybeFn!
    const list = map.get(event) ?? []
    const entry: Entry = { filter, fn }
    list.push(entry)
    map.set(event, list)
    return {
      catch(catchFn: Handler) {
        entry.catchFn = catchFn
        return this
      },
    }
  }

  const pluginOn = (event: string, a: any, b?: any) => add(pluginHandlers, event, a, b)
  const testOn = (event: string, a: any, b?: any) => add(testHandlers, event, a, b)

  register(pluginOn, options)

  async function dispatch(eventName: string, event: any): Promise<any> {
    const chain: Entry[] = [
      ...(pluginHandlers.get(eventName) ?? []),
      ...(testHandlers.get(eventName) ?? []),
    ]
    let idx = 0
    const invokeNext = async (curEvent: any): Promise<any> => {
      while (idx < chain.length && !matchesFilter(chain[idx].filter, curEvent)) {
        idx++
      }
      if (idx >= chain.length) return curEvent
      const entry = chain[idx++]
      let nextCalled = false
      const next: any = async (ev: any) => {
        nextCalled = true
        return await invokeNext(ev)
      }
      try {
        return await entry.fn($, curEvent, next)
      } catch (err: any) {
        if (entry.catchFn) {
          const catchNext: any = async (ev: any) => await invokeNext(ev)
          catchNext.called = nextCalled
          catchNext.error = {
            kind: err?.kind ?? err?.name ?? 'Error',
            message: String(err?.message ?? err),
          }
          return await entry.catchFn($, curEvent, catchNext)
        }
        throw err
      }
    }
    return await invokeNext(event)
  }

  async function dispatchCapability(eventName: string, event: any): Promise<any> {
    const res = await dispatch(eventName, event)
    if (res && typeof res === 'object' && 'deny' in res && res.deny) {
      throw new Error(String(res.deny))
    }
    if (res && typeof res === 'object' && 'value' in res) {
      return res.value
    }
    return res
  }

  const $: any = {
    session: {
      start: (e: any) => dispatch('session.start', e ?? {}),
      end: (e: any) => dispatch('session.end', e ?? {}),
    },
    prompt: {
      submit: (e: any) => dispatch('prompt.submit', e ?? {}),
      attachment: (e: any) => dispatch('prompt.attachment', e ?? {}),
      media: (e: any) => dispatchCapability('prompt.media', e ?? {}),
    },
    tool: {
      call: (e: any) => dispatch('tool.call', e ?? {}),
    },
    command: {
      register: (e: any) => dispatchCapability('command.register', e ?? {}),
      run: (e: any) => dispatch('command.run', e ?? {}),
    },
    env: {
      get: (name: string) => dispatchCapability('env.get', { name }),
    },
    ui: {
      log: (text: string) => dispatchCapability('ui.log', { text }),
      toast: (text: string) => dispatchCapability('ui.toast', { text }),
      status: (text: string) => dispatchCapability('ui.status', { text }),
      ask: async (question: string, opts: { header?: string; options?: string[] } = {}) => {
        const res = await dispatch('tool.call', {
          tool: 'AskUserQuestion',
          questions: [
            {
              question,
              header: opts.header,
              options: (opts.options ?? []).map((label) => ({ label })),
            },
          ],
        })
        if (res && typeof res === 'object' && res.deny) {
          throw new Error(String(res.deny))
        }
        return res?.result?.answers?.[question]
      },
    },
    process: {
      open: async (e: any) => {
        const val = await dispatchCapability('process.open', e ?? {})
        if (val && typeof val === 'object' && !('token' in val)) {
          return { token: `proc-token-${nextProcToken++}`, ...val }
        }
        return val
      },
      send: (e: any) => dispatchCapability('process.send', e ?? {}),
      read: (e: any) => dispatchCapability('process.read', e ?? {}),
      end: (e: any) => dispatchCapability('process.end', e ?? {}),
      close: (e: any) => dispatchCapability('process.close', e ?? {}),
      run: (argv: string[] | Record<string, unknown>, opts: Record<string, unknown> = {}) => {
        const payload = Array.isArray(argv) ? { argv, ...opts } : argv
        return dispatchCapability('process.run', payload)
      },
    },
  }

  return { $, on: testOn }
}

function claudeTest(
  name: string,
  configOrFn:
    | { options?: Record<string, unknown> }
    | (($: any, on: (event: string, fn: Handler) => void) => any),
  maybeFn?: ($: any, on: (event: string, fn: Handler) => void) => any,
) {
  const options = typeof configOrFn === 'function' ? {} : (configOrFn?.options ?? {})
  const fn = typeof configOrFn === 'function' ? configOrFn : maybeFn!
  bunTest(name, async () => {
    const { $, on } = createHarness(options)
    await fn($, on)
  })
}

plugin({
  name: 'claude-code-testing-shim',
  setup(build) {
    build.module('claude-code/testing', () => ({
      exports: {
        expect: bunExpect,
        test: claudeTest,
      },
      loader: 'object',
    }))
  },
})
