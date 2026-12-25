import { Plugin } from "@opencode/plugin"
import { LacunaGuardController, type ReviewDecision } from "./lacuna.js"
import { LacunaRpc } from "./rpc.js"

const v2Plugin = Plugin.define({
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
    guard.client.prewarm()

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
      const text = typeof event.prompt?.text === "string" ? event.prompt.text : ""
      if (!text) return
      const verdict = await guard.evaluatePrompt(String(event.sessionID), text)
      if (verdict.action === "redact") {
        event.prompt.text = verdict.text
        return
      }
      if (verdict.action === "block") {
        // Throwing during prompt admission prevents OpenCode from admitting or sending the prompt.
        throw new Error(
          verdict.reason || `Lacuna blocked your prompt before inference (${verdict.summary}).`,
        )
      }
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
      await toolHook.dispose().catch(() => {})
      await cmdReg.dispose().catch(() => {})
      await rpcReg.dispose().catch(() => {})
      guard.close()
    }
  },
})

// Export BOTH OpenCode V2 (`Plugin.define` -> `id`, `setup`) and OpenCode V1 (`server()`).
export default {
  ...v2Plugin,
  async server() {
    const guard = new LacunaGuardController({
      mode: process.env.LACUNA_OPENCODE_MODE || "redact",
      headlessAction: process.env.LACUNA_OPENCODE_HEADLESS_ACTION || "redact",
    })
    guard.client.prewarm()

    const cleanup = () => guard.close()
    process.once("exit", cleanup)
    process.once("SIGTERM", cleanup)
    process.once("SIGINT", cleanup)

    return {
      "chat.message": async (
        input: { sessionID?: string },
        output: { parts?: Array<{ type?: string; text?: string }> },
      ) => {
        if (!Array.isArray(output?.parts)) return
        for (const part of output.parts) {
          if (part && part.type === "text" && typeof part.text === "string") {
            const verdict = await guard.evaluatePrompt(String(input?.sessionID || "v1"), part.text)
            if (verdict.action === "redact") {
              part.text = verdict.text
            } else if (verdict.action === "block") {
              throw new Error(verdict.reason || `Lacuna blocked prompt (${verdict.summary}).`)
            }
          }
        }
      },
      "tool.execute.after": async (
        input: { tool?: string; sessionID?: string; args?: unknown },
        output: { output?: string },
      ) => {
        if (!output || typeof output.output !== "string") return
        const verdict = await guard.evaluateToolOutput(
          String(input?.sessionID || "v1"),
          String(input?.tool || "tool"),
          input?.args,
          output.output,
          false,
        )
        if (verdict.action === "redact" && typeof verdict.updatedResult === "string") {
          output.output = verdict.updatedResult
        } else if (verdict.action === "block") {
          output.output =
            verdict.withholdMessage || `Lacuna withheld tool output (${verdict.summary}).`
        }
      },
    }
  },
}
