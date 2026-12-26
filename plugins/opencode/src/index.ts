import { Plugin } from "@opencode/plugin"
import { LacunaGuardController, type ReviewDecision } from "./lacuna.js"
import { LacunaRpc } from "./rpc.js"

export default Plugin.define({
  id: "lacuna",
  async setup(ctx) {
    let emitReview: ((payload: any) => Promise<void>) | undefined
    let emitStatus: ((payload: any) => Promise<void>) | undefined

    const guard = new LacunaGuardController({
      ...(ctx.options as Record<string, unknown>),
      onReviewRequested: async (payload) => {
        if (emitReview) await emitReview(payload)
      },
      onStatusChanged: async (payload) => {
        if (emitStatus) await emitStatus(payload)
      },
    })

    // Pre-warm single persistent `lacuna --serve` child so even prompt #1 runs in ~6-15 ms.
    guard.prewarm()

    // Sessions whose most recent prompt was blocked by Lacuna; interrupted in the
    // `context` hook before any HTTP request is dispatched to the inference provider.
    const blockedSessions = new Map<string, number>()

    const rpcReg = await ctx.rpc.register(LacunaRpc, {
      status: async () => guard.getStatus(),
      configure: async (input) => guard.configure(input as Record<string, unknown>),
      registerUi: async (input) => {
        const { clientId, surface } = input as { clientId: string; surface: string }
        return guard.registerUi(clientId, surface)
      },
      unregisterUi: async (input) => {
        const { clientId } = input as { clientId: string }
        guard.unregisterUi(clientId)
        return { ok: true }
      },
      listPending: async () => ({ items: guard.listPendingReviews() }),
      resolveReview: async (input) => {
        const { requestId, decision } = input as { requestId: string; decision: ReviewDecision }
        return { resolved: guard.resolveReview(requestId, decision) }
      },
    })

    emitReview = (payload) => rpcReg.events.emit("reviewRequested", payload)
    emitStatus = (payload) => rpcReg.events.emit("statusChanged", payload)

    // 1. Guard incoming user prompts BEFORE attachment/skill resolution & model dispatch
    const promptHook = await ctx.session.hook("prompt", async (event) => {
      const sid = String(event.sessionID)
      guard.recordPromptAttachments(sid, event.prompt?.files)
      const text = typeof event.prompt?.text === "string" ? event.prompt.text : ""
      if (!text) return
      const messageID = typeof event.messageID === "string" ? event.messageID : undefined
      const verdict = await guard.evaluatePrompt(sid, text, messageID)
      if (verdict.action === "redact") {
        event.prompt.text = verdict.text
        return
      }
      if (verdict.action === "block") {
        // OpenCode's prompt hook wraps handlers in Effect.promise (throwing returns HTTP 500,
        // which causes OpenCode Desktop's outbox to retry "Waiting to send..." indefinitely).
        // Instead, overwrite the prompt text so zero raw secrets are ever stored or sent,
        // and interrupt the session turn inside the `context` hook before model dispatch.
        event.prompt.text =
          verdict.reason ||
          `Lacuna blocked your prompt before inference (${verdict.summary}). No secret was sent.`
        blockedSessions.set(sid, Date.now() + 15_000)
      }
    })

    // 1b. Interrupt turns for blocked prompts & guard resolved @file / text attachments BEFORE any LLM HTTP request
    const contextHook = await ctx.session.hook("context", async (event) => {
      const sid = String(event.sessionID)
      const expiresAt = blockedSessions.get(sid)
      if (expiresAt !== undefined) {
        blockedSessions.delete(sid)
        if (Date.now() <= expiresAt) {
          await ctx.session.interrupt({ sessionID: sid }).catch(() => {})
          return
        }
      }
      await guard.evaluateContextMessages(sid, event.messages)
    })

    // 2. Guard tool outputs (Read, Bash, Grep, WebFetch, MCP tools) BEFORE they reach the model
    const toolHook = await ctx.tool.hook("execute.after", async (event) => {
      if (event.status === "completed") {
        const verdict = await guard.evaluateToolOutput(
          String(event.sessionID),
          event.tool,
          event.input,
          event.result,
          false,
        )
        if (verdict.action === "redact" && verdict.updatedResult !== undefined) {
          event.result = verdict.updatedResult as typeof event.result
          return
        }
        if (verdict.action === "block") {
          event.result = {
            content:
              verdict.withholdMessage ||
              `Lacuna withheld ${event.tool} output before inference (${verdict.summary}).`,
          }
        }
        return
      }

      if (event.status === "error" && event.error && typeof event.error.message === "string") {
        const verdict = await guard.evaluateToolOutput(
          String(event.sessionID),
          event.tool,
          event.input,
          event.error.message,
          true,
        )
        if (verdict.action === "redact" && typeof verdict.updatedResult === "string") {
          event.error = { ...event.error, message: verdict.updatedResult }
        } else if (verdict.action === "block") {
          event.error = {
            ...event.error,
            message:
              verdict.withholdMessage ||
              `Lacuna withheld ${event.tool} error output before inference (${verdict.summary}).`,
          }
        }
      }
    })

    // 3. Register `/lacuna` server command for environments without TUI/GUI slash handlers
    const cmdReg = await ctx.command.transform((editor) => {
      editor.add({
        name: "lacuna",
        description: "Inspect or configure Lacuna pre-inference secret guard",
        execute: async ({ sessionID, prompt }) => {
          const raw = (prompt.text || "").trim()
          const parts = raw ? raw.split(/\s+/) : ["status"]
          const sub = (parts[0] || "status").toLowerCase()
          let reply: string

          if (sub === "on" || sub === "enable") {
            const s = guard.configure({ enabled: true })
            reply = `Lacuna guard enabled (mode: ${s.mode}).`
          } else if (sub === "off" || sub === "disable") {
            guard.configure({ enabled: false })
            reply = "Lacuna guard paused for this session. Run /lacuna on to resume."
          } else if (sub === "mode" && (parts[1] === "ask" || parts[1] === "redact" || parts[1] === "block")) {
            const s = guard.configure({ mode: parts[1] })
            reply = `Lacuna mode set to "${s.mode}".`
          } else if (sub === "reset") {
            guard.configure({ resetFalsePositives: true })
            reply = "Cleared session false-positive SHA-256 allowlist."
          } else {
            reply = guard.formatStatusText()
          }
          await ctx.session.synthetic({ sessionID, text: reply })
        },
      })
    })

    return async () => {
      await promptHook.dispose().catch(() => {})
      await contextHook.dispose().catch(() => {})
      await toolHook.dispose().catch(() => {})
      await cmdReg.dispose().catch(() => {})
      await rpcReg.dispose().catch(() => {})
      guard.close()
    }
  },
})
