import { Plugin } from "@opencode/plugin/tui"
import type { GuardStatusPayload, ReviewDecision, ReviewRequestPayload } from "./lacuna.js"
import { LacunaRpc } from "./rpc.js"

function buildChoices(req: ReviewRequestPayload, hasMultiplePreviews: boolean) {
  const options: Array<{ title: string; value: ReviewDecision | "inspect"; description: string }> = []
  if (req.hasSpans) {
    options.push({
      title: req.kind === "prompt" ? "Redact & send" : "Redact & continue",
      value: "redact",
      description: "Replace only detected secret spans with <REDACTED_LABEL_N> before inference.",
    })
  }
  options.push({
    title: req.kind === "prompt" ? "Cancel" : "Withhold from model",
    value: "block",
    description:
      req.kind === "prompt"
        ? "Block this prompt before it leaves for the inference provider."
        : "Withhold this tool output from entering the model context.",
  })
  options.push({
    title: "Continue (false positive)",
    value: "allow",
    description: "Remember this finding for the session and let content pass.",
  })
  if (hasMultiplePreviews) {
    options.push({
      title: "View all findings",
      value: "inspect",
      description: "Inspect every redacted preview before deciding.",
    })
  }
  return options
}

function formatStatusToast(status: GuardStatusPayload): string {
  const stateLabel = status.enabled ? status.mode : "paused"
  return `Lacuna (${stateLabel}) · ${status.stats.promptsScanned}p/${status.stats.toolsScanned}t scanned · ${status.stats.secretsDetected} detected · ${status.engine}`
}

export default Plugin.define({
  id: "lacuna-tui",
  async setup(context) {
    const lacuna = context.client.rpc(LacunaRpc)
    const clientId = `tui-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
    let activeReview = Promise.resolve()

    let initialStatus: GuardStatusPayload | null = null
    try {
      initialStatus = (await lacuna.registerUi({ clientId, surface: "tui" })) as GuardStatusPayload
    } catch {
      // Server part may not be active on a remote server without Lacuna installed
      return
    }
    if (initialStatus?.engineError) {
      context.ui.toast.show({ message: `Lacuna: ${initialStatus.engineError}` })
    }

    const handleReview = (req: ReviewRequestPayload) => {
      activeReview = activeReview
        .then(async () => {
          const previewLines = req.message
            .split("\n")
            .map((l) => l.trim())
            .filter((l) => l.startsWith("• "))
          const firstPreview = previewLines[0]
          const extra = previewLines.length > 1 ? ` (+${previewLines.length - 1} more)` : ""
          const title = firstPreview
            ? `Lacuna — ${req.target} | ${firstPreview.replace(/^•\s*/, "")}${extra}`
            : `Lacuna — ${req.target} (${req.summary})`

          let picked: ReviewDecision | "inspect" | undefined
          while (true) {
            picked = (await context.ui.dialog.select({
              title,
              current: req.hasSpans ? "redact" : "block",
              options: buildChoices(req, previewLines.length > 1),
            })) as ReviewDecision | "inspect" | undefined
            if (picked === "inspect") {
              await context.ui.dialog.alert({
                title: `Lacuna — ${req.target}`,
                message: req.message,
              })
              continue
            }
            break
          }

          const decision: ReviewDecision =
            picked === "redact" || picked === "allow" || picked === "block" ? picked : "block"

          await lacuna.resolveReview({ requestId: req.requestId, decision })

          if (decision === "redact") {
            context.ui.toast.show({
              message: `Lacuna redacted secret in ${req.target} (${req.summary})`,
            })
          } else if (decision === "allow") {
            context.ui.toast.show({
              message: `Lacuna allowed ${req.target} as false positive (${req.summary})`,
            })
          } else {
            context.ui.toast.show({
              message: `Lacuna blocked ${req.target} before inference (${req.summary})`,
            })
          }
        })
        .catch(async () => {
          await lacuna.resolveReview({ requestId: req.requestId, decision: "block" }).catch(() => {})
        })
    }

    const unsub = lacuna.events.on("reviewRequested", (event) => {
      handleReview(event.data as ReviewRequestPayload)
    })

    // Recover any pending reviews emitted before this TUI client registered
    void lacuna
      .listPending({})
      .then((res) => {
        const items = Array.isArray((res as { items?: unknown }).items)
          ? ((res as { items: ReviewRequestPayload[] }).items)
          : []
        for (const req of items) handleReview(req)
      })
      .catch(() => {})

    // Register `/lacuna` slash command & command palette actions in OpenCode CLI
    context.keymap.layer(() => ({
      mode: "global",
      priority: 10,
      commands: [
        {
          id: "lacuna.control",
          title: "Lacuna: Pre-inference secret guard",
          group: "Lacuna",
          palette: true,
          slash: { name: "lacuna", arguments: true },
          run: async (input?: string) => {
            const raw = (input || "").trim()
            if (!raw) {
              const status = (await lacuna.status({})) as GuardStatusPayload
              const picked = (await context.ui.dialog.select({
                title: `Lacuna (${status.enabled ? status.mode : "paused"})`,
                current: status.enabled ? `mode:${status.mode}` : "enable",
                options: [
                  {
                    title: "Show status",
                    value: "status",
                    description: `${status.engine} · ${status.fpAllowlistCount} FP hash(es)`,
                  },
                  {
                    title: "Mode: Ask interactively",
                    value: "mode:ask",
                    description: "Open a confirmation dialog whenever a secret is detected",
                  },
                  {
                    title: "Mode: Auto-redact",
                    value: "mode:redact",
                    description: "Automatically replace secrets with <REDACTED_LABEL_N>",
                  },
                  {
                    title: "Mode: Auto-block",
                    value: "mode:block",
                    description: "Block prompts and withhold tool outputs containing secrets",
                  },
                  {
                    title: status.enabled ? "Pause Lacuna" : "Resume Lacuna",
                    value: status.enabled ? "off" : "on",
                    description: "Toggle scanning for the current server session",
                  },
                  {
                    title: "Reset false-positive allowlist",
                    value: "reset",
                    description: `Clear ${status.fpAllowlistCount} remembered SHA-256 hash(es)`,
                  },
                ],
              })) as string | undefined
              if (!picked) return
              if (picked === "status") {
                await context.ui.dialog.alert({
                  title: "Lacuna Status",
                  message: [
                    `State: ${status.enabled ? "enabled" : "paused"} (mode: ${status.mode})`,
                    `Binary: ${status.binary}`,
                    `Engine: ${status.engine}`,
                    `Scanned: ${status.stats.promptsScanned} prompts, ${status.stats.toolsScanned} tools`,
                    `Actions: ${status.stats.secretsDetected} detected (${status.stats.redacted} redacted, ${status.stats.blocked} blocked, ${status.stats.falsePositivesAllowed} FP allowed)`,
                    `Session FP hashes: ${status.fpAllowlistCount}`,
                  ].join("\n"),
                })
                return
              }
              if (picked.startsWith("mode:")) {
                const mode = picked.slice(5) as "ask" | "redact" | "block"
                const next = (await lacuna.configure({ mode, enabled: true })) as GuardStatusPayload
                context.ui.toast.show({ message: `Lacuna mode set to "${next.mode}"` })
                return
              }
              if (picked === "on" || picked === "off") {
                await lacuna.configure({ enabled: picked === "on" })
                context.ui.toast.show({
                  message: picked === "on" ? "Lacuna guard resumed" : "Lacuna guard paused",
                })
                return
              }
              if (picked === "reset") {
                await lacuna.configure({ resetFalsePositives: true })
                context.ui.toast.show({ message: "Cleared Lacuna session FP allowlist" })
              }
              return
            }

            const parts = raw.split(/\s+/)
            const sub = (parts[0] || "status").toLowerCase()
            if (sub === "on" || sub === "enable") {
              await lacuna.configure({ enabled: true })
              context.ui.toast.show({ message: "Lacuna guard enabled" })
            } else if (sub === "off" || sub === "disable") {
              await lacuna.configure({ enabled: false })
              context.ui.toast.show({ message: "Lacuna guard paused" })
            } else if (
              sub === "mode" &&
              (parts[1] === "ask" || parts[1] === "redact" || parts[1] === "block")
            ) {
              await lacuna.configure({ mode: parts[1], enabled: true })
              context.ui.toast.show({ message: `Lacuna mode set to "${parts[1]}"` })
            } else if (sub === "reset") {
              await lacuna.configure({ resetFalsePositives: true })
              context.ui.toast.show({ message: "Cleared Lacuna session FP allowlist" })
            } else {
              const status = (await lacuna.status({})) as GuardStatusPayload
              context.ui.toast.show({ message: formatStatusToast(status) })
            }
          },
        },
      ],
      bindings: [],
    }))

    return async () => {
      unsub()
      await lacuna.unregisterUi({ clientId }).catch(() => {})
    }
  },
})
