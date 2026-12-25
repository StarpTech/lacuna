import plugin from "@opencode/plugin"
import ui from "@opencode/ui"

type GuardMode = "ask" | "redact" | "block"
type ReviewDecision = "redact" | "allow" | "block"

interface GuardStatus {
  enabled: boolean
  mode: GuardMode
  headlessAction: "block" | "redact"
  guardToolOutputs: boolean
  binary: string
  engine: string
  interactiveClients: number
  fpAllowlistCount: number
  stats: {
    promptsScanned: number
    toolsScanned: number
    secretsDetected: number
    redacted: number
    blocked: number
    falsePositivesAllowed: number
  }
}

interface ReviewRequest {
  requestId: string
  sessionID: string
  kind: "prompt" | "tool"
  target: string
  summary: string
  message: string
  hasSpans: boolean
}

export default plugin.defineWindow((ctx: any) => {
  const Server = ctx.GetService("Server")
  const Dialog = ctx.GetService("Dialog")
  const Toast = ctx.GetService("Toast")
  const Layout = ctx.GetService("Layout")
  const changed = ctx.CreateSignal()

  const clientId = `desktop-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
  let status: GuardStatus | null = null
  let errorMsg = ""
  let reviewQueue: Promise<void> = Promise.resolve()

  function applyStatus(next: GuardStatus | null, err = "") {
    status = next
    errorMsg = err
    changed.Fire()
  }

  function registerAndSync() {
    if (!Server.IsLive()) return
    task.spawn(async () => {
      const res = await Server.RpcAsync("lacuna", "registerUi", {
        clientId,
        surface: "desktop",
      })
      if (res.ok && res.json) {
        applyStatus(res.json as GuardStatus)
      } else {
        applyStatus(status, res.error || "Lacuna server plugin not active")
      }
    })
  }

  function refreshStatus() {
    if (!Server.IsLive()) {
      applyStatus(null, "Server offline")
      return
    }
    task.spawn(async () => {
      const res = await Server.RpcAsync("lacuna", "status", {})
      if (res.ok && res.json) {
        applyStatus(res.json as GuardStatus)
      } else {
        applyStatus(status, res.error || "Unable to query Lacuna status")
      }
    })
  }

  function updateConfig(patch: Record<string, unknown>, toastMsg?: string) {
    task.spawn(async () => {
      const res = await Server.RpcAsync("lacuna", "configure", patch)
      if (res.ok && res.json) {
        applyStatus(res.json as GuardStatus)
        if (toastMsg) Toast.Success("Lacuna", toastMsg)
      } else {
        Toast.Error("Lacuna", res.error || "Failed to update settings")
      }
    })
  }

  // Subscribe to live status updates & interactive secret review prompts from the server
  Server.Connected.Connect((connected: boolean) => {
    if (connected) {
      registerAndSync()
    } else {
      applyStatus(null, "Server disconnected")
    }
  })

  Server.OnEvent("rpc.lacuna.statusChanged").Connect((ev: { data?: GuardStatus }) => {
    if (ev && ev.data) {
      applyStatus(ev.data)
    }
  })

  Server.OnEvent("rpc.lacuna.reviewRequested").Connect((ev: { data?: ReviewRequest }) => {
    const req = ev?.data
    if (!req || !req.requestId) return

    reviewQueue = reviewQueue
      .then(async () => {
        const options: Array<{ value: ReviewDecision; label: string; description: string }> = []
        if (req.hasSpans) {
          options.push({
            value: "redact",
            label: req.kind === "prompt" ? "Redact & send" : "Redact & continue",
            description: "Replace only detected secret spans with <REDACTED_LABEL_N> before inference.",
          })
        }
        options.push({
          value: "block",
          label: req.kind === "prompt" ? "Cancel" : "Withhold from model",
          description:
            req.kind === "prompt"
              ? "Stop this prompt before it reaches the inference provider."
              : "Withhold this tool output from entering model context.",
        })
        options.push({
          value: "allow",
          label: "Continue (false positive)",
          description: "Remember only the SHA-256 hash for this session and let content pass.",
        })

        const picked = await Dialog.SelectAsync({
          title: `Lacuna detected a secret in ${req.target}`,
          body: req.message,
          value: req.hasSpans ? "redact" : "block",
          options,
        })

        const decision: ReviewDecision =
          picked === "redact" || picked === "allow" || picked === "block" ? picked : "block"

        await Server.RpcAsync("lacuna", "resolveReview", {
          requestId: req.requestId,
          decision,
        })

        if (decision === "redact") {
          Toast.Success("Lacuna", `Redacted secret in ${req.target} (${req.summary})`)
        } else if (decision === "allow") {
          Toast.Info("Lacuna", `Allowed ${req.target} as false positive (${req.summary})`)
        } else {
          Toast.Info("Lacuna", `Blocked ${req.target} before inference (${req.summary})`)
        }
        refreshStatus()
      })
      .catch(async () => {
        await Server.RpcAsync("lacuna", "resolveReview", {
          requestId: req.requestId,
          decision: "block",
        }).catch(() => {})
      })
  })

  ctx.Disposing.Connect(() => {
    task.spawn(async () => {
      await Server.RpcAsync("lacuna", "unregisterUi", { clientId }).catch(() => {})
    })
  })

  registerAndSync()

  // Titlebar pill showing live mode
  ctx.AddTitlebarItem({
    id: "status-pill",
    alwaysInTitlebar: true,
    show: () => {
      const label = status ? `Lacuna · ${status.enabled ? status.mode : "paused"}` : "Lacuna"
      return { icon: "lacuna:lacuna", label }
    },
    run: () => Layout.TogglePanel("main"),
  })

  // Slash & palette command
  ctx.AddCommand({
    id: "toggle",
    title: "Lacuna: Toggle Secret Guard Panel",
    slash: { name: "lacuna" },
    run: () => Layout.TogglePanel("main"),
  })

  function renderControls(view: any, keyPrefix: string) {
    const live = Server.IsLive()
    const version = `${live}:${changed.Version()}`
    return view.Memo(keyPrefix, version, () => {
      if (!status) {
        return ui.col({ w: "full", pad: 16, gap: 10 }, [
          ui.text("Lacuna Pre-Inference Secret Guard", { size: 15, weight: "semibold" }),
          ui.text(errorMsg || "Connecting to Lacuna server plugin...", {
            size: 13,
            color: "text-weak",
          }),
          ui.button({
            text: "Retry",
            size: "small",
            disabled: !live,
            onPress: view.Handler(() => registerAndSync()),
          }),
        ])
      }

      const s = status
      return ui.col({ w: "full", pad: 16, gap: 14 }, [
        ui.row({ align: "center", justify: "between" }, [
          ui.text("Lacuna Pre-Inference Guard", { size: 15, weight: "semibold" }),
          ui.badge({
            text: s.enabled ? s.mode.toUpperCase() : "PAUSED",
            variant: s.enabled ? "accent" : "default",
          }),
        ]),
        ui.text(
          "Scans prompts and tool outputs locally (~6-15 ms warm, zero regex, zero network egress) before inference.",
          { size: 12, color: "text-weak" },
        ),
        ui.col({ gap: 6 }, [
          ui.text("Detection mode", { size: 12, weight: "medium" }),
          ui.row({ gap: 8 }, [
            ui.button({
              text: "Ask",
              size: "small",
              variant: s.mode === "ask" ? "primary" : "secondary",
              onPress: view.Handler(() => updateConfig({ mode: "ask", enabled: true }, "Mode: ask")),
            }),
            ui.button({
              text: "Redact",
              size: "small",
              variant: s.mode === "redact" ? "primary" : "secondary",
              onPress: view.Handler(() =>
                updateConfig({ mode: "redact", enabled: true }, "Mode: auto-redact"),
              ),
            }),
            ui.button({
              text: "Block",
              size: "small",
              variant: s.mode === "block" ? "primary" : "secondary",
              onPress: view.Handler(() =>
                updateConfig({ mode: "block", enabled: true }, "Mode: auto-block"),
              ),
            }),
          ]),
        ]),
        ui.row({ gap: 8 }, [
          ui.button({
            text: s.enabled ? "Pause guard" : "Resume guard",
            size: "small",
            onPress: view.Handler(() =>
              updateConfig(
                { enabled: !s.enabled },
                s.enabled ? "Lacuna guard paused" : "Lacuna guard resumed",
              ),
            ),
          }),
          ui.button({
            text: `Reset FP allowlist (${s.fpAllowlistCount})`,
            size: "small",
            disabled: s.fpAllowlistCount === 0,
            onPress: view.Handler(() =>
              updateConfig({ resetFalsePositives: true }, "Cleared session FP SHA-256 allowlist"),
            ),
          }),
          ui.button({
            text: "Refresh",
            size: "small",
            onPress: view.Handler(() => refreshStatus()),
          }),
        ]),
        ui.frame({ direction: "col", w: "full", pad: 12, gap: 6, fill: "surface-1" }, [
          ui.text(`Binary: ${s.binary}`, { size: 12 }),
          ui.text(`Engine: ${s.engine}`, { size: 12 }),
          ui.text(
            `Session: ${s.stats.promptsScanned} prompts, ${s.stats.toolsScanned} tools scanned`,
            { size: 12 },
          ),
          ui.text(
            `Detected: ${s.stats.secretsDetected} (${s.stats.redacted} redacted · ${s.stats.blocked} withheld · ${s.stats.falsePositivesAllowed} FP allowed)`,
            { size: 12, color: "text-weak" },
          ),
        ]),
      ])
    })
  }

  // Side panel & dedicated Settings page in OpenCode Desktop
  ctx.AddPanel({
    id: "main",
    title: "Lacuna",
    icon: "lacuna:lacuna",
    render: (view: any) => renderControls(view, "lacuna-panel"),
  })

  ctx.AddSettingsPage({
    id: "lacuna-settings",
    title: "Lacuna",
    description: "Pre-inference pure-neural secret guard (~6-15 ms warm local worker)",
    icon: "lacuna:lacuna",
    render: (view: any) => renderControls(view, "lacuna-settings"),
  })
})
