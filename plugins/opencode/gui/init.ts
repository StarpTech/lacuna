import plugin from "@opencode/plugin"
import ui from "@opencode/ui"

type GuardMode = "ask" | "redact" | "block"
type ReviewDecision = "redact" | "allow" | "block"

interface GuardStats {
  promptsScanned: number
  toolsScanned: number
  secretsDetected: number
  redacted: number
  blocked: number
  falsePositivesAllowed: number
}

interface GuardStatus {
  enabled: boolean
  mode: GuardMode
  headlessAction: "block" | "redact"
  guardToolOutputs: boolean
  binary: string
  engine: string
  engineError?: string
  interactiveClients: number
  fpAllowlistCount: number
  stats: GuardStats
}

interface ReviewFinding {
  label: string
  severity: string
  line?: number
  charLength: number
  snippet: string
  afterHint?: string
}

interface ReviewRequest {
  requestId: string
  sessionID: string
  kind: "prompt" | "tool"
  target: string
  summary: string
  message: string
  hasSpans: boolean
  findings: ReviewFinding[]
  totalFindings: number
}

interface RpcTarget {
  server?: string
  directory?: string
}

interface ActiveReviewState {
  req: ReviewRequest
  resolve: (decision: ReviewDecision) => void
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null
}

function unwrapRpcOutput<T>(json: unknown): T | null {
  const rec = asRecord(json)
  if (!rec) return null
  if (Object.prototype.hasOwnProperty.call(rec, "output")) {
    return (rec.output as T) ?? null
  }
  const nested = asRecord(rec.data)
  if (nested && Object.prototype.hasOwnProperty.call(nested, "output")) {
    return (nested.output as T) ?? null
  }
  return rec as T
}

function unwrapEventPayload<T>(ev: unknown): T | null {
  const rec = asRecord(ev)
  if (!rec) return null
  const first = asRecord(rec.data)
  if (!first) return null
  const second = asRecord(first.data)
  if (
    second &&
    typeof first.enabled !== "boolean" &&
    typeof first.requestId !== "string"
  ) {
    return second as T
  }
  return first as T
}

function num(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback
}

function normalizeStatus(raw: unknown): GuardStatus | null {
  const rec = asRecord(unwrapRpcOutput(raw))
  if (!rec || typeof rec.enabled !== "boolean" || typeof rec.mode !== "string") {
    return null
  }
  const mode: GuardMode =
    rec.mode === "ask" || rec.mode === "redact" || rec.mode === "block" ? rec.mode : "ask"
  const headlessAction: "block" | "redact" =
    rec.headlessAction === "redact" ? "redact" : "block"
  const rawStats = asRecord(rec.stats)
  const engineError =
    typeof rec.engineError === "string" && rec.engineError.trim() ? rec.engineError.trim() : undefined

  return {
    enabled: rec.enabled,
    mode,
    headlessAction,
    guardToolOutputs: typeof rec.guardToolOutputs === "boolean" ? rec.guardToolOutputs : true,
    binary: typeof rec.binary === "string" ? rec.binary : "unknown",
    engine: typeof rec.engine === "string" ? rec.engine : "unknown",
    ...(engineError ? { engineError } : {}),
    interactiveClients: num(rec.interactiveClients),
    fpAllowlistCount: num(rec.fpAllowlistCount),
    stats: {
      promptsScanned: num(rawStats?.promptsScanned),
      toolsScanned: num(rawStats?.toolsScanned),
      secretsDetected: num(rawStats?.secretsDetected),
      redacted: num(rawStats?.redacted),
      blocked: num(rawStats?.blocked),
      falsePositivesAllowed: num(rawStats?.falsePositivesAllowed),
    },
  }
}

function normalizeFinding(raw: unknown): ReviewFinding | null {
  const rec = asRecord(raw)
  if (!rec || typeof rec.snippet !== "string") return null
  const line =
    typeof rec.line === "number" && Number.isFinite(rec.line) && rec.line >= 1
      ? Math.floor(rec.line)
      : undefined
  const afterHint =
    typeof rec.afterHint === "string" && rec.afterHint.trim() ? rec.afterHint.trim() : undefined
  return {
    label: typeof rec.label === "string" && rec.label.trim() ? rec.label.trim() : "secret",
    severity:
      typeof rec.severity === "string" && rec.severity.trim()
        ? rec.severity.trim().toLowerCase()
        : "high",
    ...(line !== undefined ? { line } : {}),
    charLength: Math.max(1, Math.floor(num(rec.charLength, 1))),
    snippet: rec.snippet,
    ...(afterHint ? { afterHint } : {}),
  }
}

function normalizeReviewRequest(raw: unknown): ReviewRequest | null {
  const rec = asRecord(raw)
  if (!rec || typeof rec.requestId !== "string" || !rec.requestId) return null
  const findings: ReviewFinding[] = []
  if (Array.isArray(rec.findings)) {
    for (const item of rec.findings) {
      const parsed = normalizeFinding(item)
      if (parsed) findings.push(parsed)
    }
  }
  const totalFindings = Math.max(findings.length, Math.floor(num(rec.totalFindings, findings.length)))
  return {
    requestId: rec.requestId,
    sessionID: typeof rec.sessionID === "string" ? rec.sessionID : "",
    kind: rec.kind === "tool" ? "tool" : "prompt",
    target: typeof rec.target === "string" && rec.target ? rec.target : "content",
    summary: typeof rec.summary === "string" && rec.summary ? rec.summary : "suspected secret",
    message: typeof rec.message === "string" ? rec.message : "Lacuna detected a suspected secret.",
    hasSpans: Boolean(rec.hasSpans),
    findings,
    totalFindings,
  }
}

function formatBadgeLabel(raw: string): string {
  const words = raw
    .trim()
    .split(/[\s_]+/)
    .filter(Boolean)
  if (words.length === 0) return "Secret"
  return words.map((w) => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase()).join(" ")
}

function buildMaskedSegments(snippet: string): UiRichItem[] {
  const token = "<REDACTED>"
  const parts = snippet.split(token)
  const items: UiRichItem[] = []
  for (let i = 0; i < parts.length; i += 1) {
    if (parts[i]) {
      items.push({ text: parts[i], color: "text-base", mono: true })
    }
    if (i < parts.length - 1) {
      items.push({ text: token, color: "status-warning", weight: "semibold", mono: true })
    }
  }
  if (items.length === 0) {
    items.push({ text: token, color: "status-warning", weight: "semibold", mono: true })
  }
  return items
}

function targetKey(target: RpcTarget): string {
  return `${target.server || ""}\n${target.directory || ""}`
}

function rpcOptions(target: RpcTarget): ServerRequestOptions | undefined {
  const opts: ServerRequestOptions = {}
  if (target.server) opts.server = target.server
  if (target.directory) opts.directory = target.directory
  return opts.server || opts.directory ? opts : undefined
}

function extractRpcError(res: ServerResponse<unknown>, fallback: string): string {
  if (typeof res.error === "string" && res.error.trim()) return res.error.trim()
  const rec = asRecord(res.json)
  if (rec && typeof rec.message === "string" && rec.message.trim()) return rec.message.trim()
  return fallback
}

export default plugin.defineWindow((ctx) => {
  const Server = ctx.GetService("Server")
  const Dialog = ctx.GetService("Dialog")
  const Toast = ctx.GetService("Toast")
  const Layout = ctx.GetService("Layout")
  const Sessions = ctx.GetService("Sessions")
  const Composer = ctx.GetService("Composer")
  const changed = ctx.CreateSignal()
  const reviewChanged = ctx.CreateSignal()

  const clientId = `desktop-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
  let status: GuardStatus | null = null
  let errorMsg = ""
  let reviewQueue: Promise<void> = Promise.resolve()
  let activeReview: ActiveReviewState | null = null
  let lastEngineErrorToast = ""
  const registeredTargets = new Map<string, RpcTarget>()
  const handledReviews = new Set<string>()
  let titlebarContribution: Contribution | null = null

  const useCustomDialog =
    typeof ctx.AddDialog === "function" &&
    typeof Dialog?.Open === "function" &&
    typeof Dialog?.Close === "function"

  function settleActiveReview(decision: ReviewDecision, closeModal: boolean) {
    const cur = activeReview
    if (!cur) return
    activeReview = null
    reviewChanged.Fire()
    if (closeModal) {
      Dialog.Close()
    }
    cur.resolve(decision)
  }

  function renderFindingCard(f: ReviewFinding, idx: number): UiNode {
    const severityVariant = f.severity === "critical" ? "danger" : "warning"
    return ui.frame(
      {
        key: `finding-${idx}`,
        direction: "col",
        w: "full",
        pad: 10,
        gap: 6,
        fill: "surface-1",
        border: "border-weak",
        borderWidth: 1,
        radius: 8,
      },
      [
        ui.row({ w: "full", align: "center", justify: "between", gap: 8 }, [
          ui.row({ align: "center", gap: 6 }, [
            f.line !== undefined
              ? ui.badge({
                  text: `Line ${f.line}`,
                  variant: "neutral",
                  mono: true,
                })
              : null,
            ui.badge({
              text: formatBadgeLabel(f.label),
              variant: severityVariant,
            }),
          ]),
          ui.text(`${f.charLength} chars`, {
            size: 11,
            color: "text-weaker",
            mono: true,
            tabular: true,
          }),
        ]),
        ui.frame(
          {
            direction: "col",
            w: "full",
            px: 10,
            py: 7,
            gap: 4,
            fill: "bg-weak",
            border: "border-weak",
            borderWidth: 1,
            radius: 6,
          },
          [
            typeof ui.rich === "function"
              ? ui.rich(buildMaskedSegments(f.snippet), { size: 12, mono: true, wrap: true })
              : ui.text(f.snippet, { size: 12, mono: true, wrap: true }),
            f.afterHint
              ? ui.text(`After: ${f.afterHint}`, {
                  size: 11,
                  color: "text-weaker",
                  mono: true,
                  truncate: true,
                })
              : null,
          ],
        ),
      ],
    )
  }

  function renderReviewDialog(view: View): UiNode | null {
    const version = `${activeReview?.req.requestId ?? "none"}:${reviewChanged.Version()}`
    return view.Memo("lacuna-review-dialog", version, () => {
      const cur = activeReview
      if (!cur) return null
      const { req } = cur
      const count = req.totalFindings > 0 ? req.totalFindings : req.findings.length
      const heading =
        count > 1 ? `${count} secrets detected` : "Secret detected"
      const subtitle =
        req.kind === "prompt"
          ? "Intercepted in your prompt before leaving for the model"
          : `Intercepted in ${req.target} before entering model context`
      const extraCount = Math.max(0, req.totalFindings - req.findings.length)

      const findingsContent =
        req.findings.length > 0
          ? ui.col(
              {
                w: "full",
                gap: 8,
                scrollY: req.findings.length > 3,
                maxH: 260,
              },
              [
                ...req.findings.map((f, idx) => renderFindingCard(f, idx)),
                extraCount > 0
                  ? ui.text(`+${extraCount} more finding(s) in ${req.target}`, {
                      size: 11,
                      color: "text-weaker",
                    })
                  : null,
              ],
            )
          : ui.frame(
              {
                direction: "col",
                w: "full",
                pad: 12,
                gap: 4,
                fill: "surface-1",
                border: "border-weak",
                borderWidth: 1,
                radius: 8,
              },
              [
                ui.text(req.summary, { size: 12, weight: "medium", color: "status-warning" }),
                ui.text(req.message, { size: 12, color: "text-weak", wrap: true }),
              ],
            )

      return ui.col({ key: "lacuna-review-root", w: "full" }, [
        ui.dialogHeader({
          title: heading,
          description: subtitle,
          badge: "Lacuna",
        }),
        ui.col({ w: "full", px: 16, pb: 16, gap: 12 }, [
          findingsContent,
          ui.text(
            req.hasSpans
              ? "Redacting replaces only the secret spans. Allowing remembers only a SHA-256 hash for this session."
              : "Allowing remembers only a SHA-256 hash for this session.",
            { size: 11, color: "text-weaker", wrap: true },
          ),
          ui.divider(),
          ui.row({ w: "full", align: "center", justify: "between", gap: 8, wrap: true }, [
            ui.button({
              text: "Allow (false positive)",
              size: "small",
              variant: "ghost-muted",
              onPress: view.Handler(() => settleActiveReview("allow", true)),
            }),
            ui.row({ align: "center", gap: 8 }, [
              ui.button({
                text: req.kind === "prompt" ? "Block prompt" : "Withhold",
                size: "normal",
                variant: req.hasSpans ? "outline" : "danger",
                autofocus: !req.hasSpans,
                onPress: view.Handler(() => settleActiveReview("block", true)),
              }),
              req.hasSpans
                ? ui.button({
                    text: req.kind === "prompt" ? "Redact & send" : "Redact & continue",
                    size: "normal",
                    variant: "primary",
                    autofocus: true,
                    onPress: view.Handler(() => settleActiveReview("redact", true)),
                  })
                : null,
            ]),
          ]),
        ]),
      ])
    })
  }

  if (useCustomDialog) {
    ctx.AddDialog({
      id: "review",
      title: "Lacuna Secret Guard",
      size: "normal",
      radius: 10,
      layer: "elevated",
      render: (view) => renderReviewDialog(view),
      onDismiss: () => {
        settleActiveReview("block", false)
      },
    })
  }

  function promptUserForDecision(req: ReviewRequest): Promise<ReviewDecision> {
    if (useCustomDialog) {
      return new Promise<ReviewDecision>((resolve) => {
        activeReview = { req, resolve }
        reviewChanged.Fire()
        Dialog.Open("review", { requestId: req.requestId })
      })
    }

    const options: DialogSelectOption[] = []
    if (req.hasSpans) {
      options.push({
        value: "redact",
        label: req.kind === "prompt" ? "Redact & send" : "Redact & continue",
        description: "Replace only detected secret spans with <REDACTED_LABEL_N> before inference.",
      })
    }
    options.push({
      value: "block",
      label: req.kind === "prompt" ? "Block prompt" : "Withhold from model",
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

    return Dialog.SelectAsync({
      title: `Lacuna detected a secret in ${req.target}`,
      body: req.message,
      value: req.hasSpans ? "redact" : "block",
      options,
    }).then((picked) =>
      picked === "redact" || picked === "allow" || picked === "block" ? picked : "block",
    )
  }

  function activeTarget(): RpcTarget {
    const routed = Sessions?.Routed?.()
    if (routed && (routed.directory || routed.serverId)) {
      return {
        server: routed.serverId || undefined,
        directory: routed.directory || undefined,
      }
    }
    const dir = Composer?.Directory?.()
    if (typeof dir === "string" && dir.trim()) {
      return { directory: dir.trim() }
    }
    return {}
  }

  function applyStatus(next: GuardStatus | null, err = "") {
    status = next
    errorMsg = err
    if (next?.engineError && next.engineError !== lastEngineErrorToast) {
      lastEngineErrorToast = next.engineError
      Toast.Error("Lacuna", next.engineError)
    } else if (next && !next.engineError) {
      lastEngineErrorToast = ""
    }
    changed.Fire()
    titlebarContribution?.Refresh()
  }

  function resolveTargetForReview(
    req: ReviewRequest,
    ev?: { serverId?: unknown; directory?: unknown },
  ): RpcTarget {
    const server =
      typeof ev?.serverId === "string" && ev.serverId ? ev.serverId : activeTarget().server
    if (typeof ev?.directory === "string" && ev.directory.trim()) {
      return { server, directory: ev.directory.trim() }
    }
    if (req.sessionID && typeof Sessions?.Get === "function") {
      const sess = Sessions.Get(req.sessionID, server) ?? Sessions.Get(req.sessionID)
      if (sess && (sess.directory || sess.serverId)) {
        return {
          server: sess.serverId || server,
          directory: sess.directory || undefined,
        }
      }
    }
    const active = activeTarget()
    return {
      server: server || active.server,
      directory: active.directory,
    }
  }

  async function sendResolveReview(
    requestId: string,
    decision: ReviewDecision,
    primaryTarget: RpcTarget,
  ): Promise<{ resolved: boolean; target: RpcTarget }> {
    const candidates: RpcTarget[] = []
    const seen = new Set<string>()
    const addCandidate = (t: RpcTarget) => {
      const k = targetKey(t)
      if (seen.has(k)) return
      seen.add(k)
      candidates.push(t)
    }
    addCandidate(primaryTarget)
    addCandidate(activeTarget())
    for (const t of registeredTargets.values()) addCandidate(t)
    addCandidate({})

    for (const cand of candidates) {
      try {
        const res = await Server.RpcAsync(
          "lacuna",
          "resolveReview",
          { requestId, decision },
          rpcOptions(cand),
        )
        if (!res.ok) continue
        const out = asRecord(unwrapRpcOutput(res.json))
        if (out?.resolved === true) {
          return { resolved: true, target: cand }
        }
      } catch {
        // Try next workspace target
      }
    }
    return { resolved: false, target: primaryTarget }
  }

  function enqueueReview(req: ReviewRequest, target: RpcTarget) {
    if (handledReviews.has(req.requestId)) return
    handledReviews.add(req.requestId)
    if (handledReviews.size > 256) {
      const oldest = handledReviews.values().next().value
      if (oldest) handledReviews.delete(oldest)
    }

    reviewQueue = reviewQueue
      .then(async () => {
        const decision = await promptUserForDecision(req)

        const { resolved, target: resolvedTarget } = await sendResolveReview(
          req.requestId,
          decision,
          target,
        )

        if (resolved) {
          if (decision === "redact") {
            Toast.Success("Lacuna", `Redacted secret in ${req.target} (${req.summary})`)
          } else if (decision === "allow") {
            Toast.Info("Lacuna", `Allowed ${req.target} as false positive (${req.summary})`)
          } else {
            Toast.Info("Lacuna", `Blocked ${req.target} before inference (${req.summary})`)
          }
        }
        refreshStatus(resolvedTarget)
      })
      .catch(async () => {
        await sendResolveReview(req.requestId, "block", target).catch(() => {})
      })
  }

  function syncPendingReviews(target: RpcTarget) {
    task.spawn(async () => {
      const res = await Server.RpcAsync("lacuna", "listPending", {}, rpcOptions(target))
      if (!res.ok) return
      const out = asRecord(unwrapRpcOutput(res.json))
      const items = Array.isArray(out?.items) ? out.items : []
      for (const item of items) {
        const req = normalizeReviewRequest(item)
        if (req) enqueueReview(req, target)
      }
    })
  }

  function registerBackgroundOpenSessions(activeKey: string) {
    const open = Sessions?.Open?.()
    if (!Array.isArray(open)) return
    const seen = new Set<string>([activeKey])
    for (const s of open) {
      if (!s || (!s.directory && !s.serverId)) continue
      const t: RpcTarget = {
        server: s.serverId || undefined,
        directory: s.directory || undefined,
      }
      const key = targetKey(t)
      if (seen.has(key)) continue
      seen.add(key)
      registeredTargets.set(key, t)
      task.spawn(async () => {
        const res = await Server.RpcAsync(
          "lacuna",
          "registerUi",
          { clientId, surface: "desktop" },
          rpcOptions(t),
        )
        if (res.ok) syncPendingReviews(t)
      })
    }
  }

  function registerAndSync(target: RpcTarget = activeTarget()) {
    if (!Server.IsLive()) return
    const key = targetKey(target)
    registeredTargets.set(key, target)
    registerBackgroundOpenSessions(key)
    task.spawn(async () => {
      const res = await Server.RpcAsync(
        "lacuna",
        "registerUi",
        {
          clientId,
          surface: "desktop",
        },
        rpcOptions(target),
      )
      const parsed = res.ok ? normalizeStatus(res.json) : null
      if (parsed) {
        applyStatus(parsed)
        syncPendingReviews(target)
      } else {
        applyStatus(
          status,
          extractRpcError(res, "Lacuna server plugin not active in this workspace"),
        )
      }
    })
  }

  function refreshStatus(target: RpcTarget = activeTarget()) {
    if (!Server.IsLive()) {
      applyStatus(null, "Server offline")
      return
    }
    task.spawn(async () => {
      const res = await Server.RpcAsync("lacuna", "status", {}, rpcOptions(target))
      const parsed = res.ok ? normalizeStatus(res.json) : null
      if (parsed) {
        applyStatus(parsed)
      } else {
        applyStatus(status, extractRpcError(res, "Unable to query Lacuna status"))
      }
    })
  }

  function updateConfig(patch: Record<string, unknown>, toastMsg?: string) {
    const target = activeTarget()
    task.spawn(async () => {
      const res = await Server.RpcAsync("lacuna", "configure", patch, rpcOptions(target))
      const parsed = res.ok ? normalizeStatus(res.json) : null
      if (parsed) {
        applyStatus(parsed)
        if (toastMsg) Toast.Success("Lacuna", toastMsg)
      } else {
        Toast.Error("Lacuna", extractRpcError(res, "Failed to update settings"))
      }
    })
  }

  // Subscribe to connection & routed-session changes so every workspace directory gets registered
  Server.Connected.Connect((connected) => {
    if (connected) {
      registerAndSync(activeTarget())
    } else {
      applyStatus(null, "Server disconnected")
    }
  })

  Sessions?.RoutedChanged?.Connect((session) => {
    if (!Server.IsLive()) return
    const target: RpcTarget = session
      ? { server: session.serverId || undefined, directory: session.directory || undefined }
      : activeTarget()
    registerAndSync(target)
  })

  Server.OnEvent("rpc.lacuna.statusChanged", { allServers: true }).Connect((ev) => {
    const parsed = normalizeStatus(unwrapEventPayload(ev))
    if (!parsed) return
    const current = activeTarget()
    if (!status || !ev?.directory || !current.directory || ev.directory === current.directory) {
      applyStatus(parsed)
    }
  })

  Server.OnEvent("rpc.lacuna.reviewRequested", { allServers: true }).Connect((ev) => {
    const req = normalizeReviewRequest(unwrapEventPayload(ev))
    if (!req) return
    enqueueReview(req, resolveTargetForReview(req, ev))
  })

  ctx.Disposing.Connect(() => {
    settleActiveReview("block", false)
    const targets = [...registeredTargets.values()]
    registeredTargets.clear()
    task.spawn(async () => {
      for (const target of targets) {
        await Server.RpcAsync("lacuna", "unregisterUi", { clientId }, rpcOptions(target)).catch(
          () => {},
        )
      }
    })
  })

  registerAndSync()

  // Titlebar pill showing live mode
  titlebarContribution = ctx.AddTitlebarItem({
    id: "status-pill",
    alwaysInTitlebar: true,
    show: () => {
      const label = !status
        ? "Lacuna"
        : status.engineError
          ? "Lacuna · update needed"
          : `Lacuna · ${status.enabled ? status.mode : "paused"}`
      return { icon: "lacuna", label }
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

  function renderControls(view: View, keyPrefix: string) {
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
      const stats = s.stats
      const badgeText = s.engineError ? "ERROR" : s.enabled ? s.mode.toUpperCase() : "PAUSED"
      const badgeVariant = s.engineError ? "warning" : s.enabled ? "accent" : "neutral"

      return ui.col({ w: "full", pad: 16, gap: 14 }, [
        ui.row({ align: "center", justify: "between" }, [
          ui.text("Lacuna Pre-Inference Guard", { size: 15, weight: "semibold" }),
          ui.badge({
            text: badgeText,
            variant: badgeVariant,
          }),
        ]),
        ui.text(
          "Scans prompts and tool outputs locally (~6-15 ms warm, zero regex, zero network egress) before inference.",
          { size: 12, color: "text-weak", wrap: true },
        ),
        s.engineError
          ? ui.frame(
              {
                direction: "col",
                w: "full",
                pad: 10,
                gap: 4,
                fill: "status-warning-bg",
                border: "status-warning",
                borderWidth: 1,
                radius: 6,
              },
              [
                ui.text("Lacuna CLI update required", {
                  size: 12,
                  weight: "semibold",
                  color: "status-warning",
                }),
                ui.text(s.engineError, { size: 12, color: "text-base", wrap: true, selectable: true }),
              ],
            )
          : null,
        ui.col({ gap: 6 }, [
          ui.text("Detection mode", { size: 12, weight: "medium" }),
          ui.row({ gap: 8 }, [
            ui.button({
              text: "Ask",
              size: "small",
              variant: s.mode === "ask" ? "primary" : "neutral",
              onPress: view.Handler(() => updateConfig({ mode: "ask", enabled: true }, "Mode: ask")),
            }),
            ui.button({
              text: "Redact",
              size: "small",
              variant: s.mode === "redact" ? "primary" : "neutral",
              onPress: view.Handler(() =>
                updateConfig({ mode: "redact", enabled: true }, "Mode: auto-redact"),
              ),
            }),
            ui.button({
              text: "Block",
              size: "small",
              variant: s.mode === "block" ? "primary" : "neutral",
              onPress: view.Handler(() =>
                updateConfig({ mode: "block", enabled: true }, "Mode: auto-block"),
              ),
            }),
          ]),
        ]),
        ui.row({ gap: 8, wrap: true }, [
          ui.button({
            text: s.enabled ? "Pause guard" : "Resume guard",
            size: "small",
            variant: "neutral",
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
            variant: "neutral",
            disabled: s.fpAllowlistCount === 0,
            onPress: view.Handler(() =>
              updateConfig({ resetFalsePositives: true }, "Cleared session FP SHA-256 allowlist"),
            ),
          }),
          ui.button({
            text: "Refresh",
            size: "small",
            variant: "neutral",
            onPress: view.Handler(() => refreshStatus()),
          }),
        ]),
        ui.frame(
          {
            direction: "col",
            w: "full",
            pad: 12,
            gap: 6,
            fill: "surface-1",
            border: "border-weak",
            borderWidth: 1,
            radius: 8,
          },
          [
            ui.text(`Binary: ${s.binary}`, { size: 12, wrap: true }),
            ui.text(`Engine: ${s.engine}`, { size: 12, wrap: true }),
            ui.text(
              `Session: ${stats.promptsScanned} prompts, ${stats.toolsScanned} tools scanned`,
              { size: 12 },
            ),
            ui.text(
              `Detected: ${stats.secretsDetected} (${stats.redacted} redacted · ${stats.blocked} withheld · ${stats.falsePositivesAllowed} FP allowed)`,
              { size: 12, color: "text-weak", wrap: true },
            ),
          ],
        ),
      ])
    })
  }

  // Side panel & dedicated Settings page in OpenCode Desktop
  ctx.AddPanel({
    id: "main",
    title: "Lacuna",
    icon: "lacuna",
    render: (view) => renderControls(view, "lacuna-panel"),
  })

  ctx.AddSettingsPage({
    id: "lacuna-settings",
    title: "Lacuna",
    description: "Pre-inference pure-neural secret guard (~6-15 ms warm local worker)",
    icon: "lacuna",
    render: (view) => renderControls(view, "lacuna-settings"),
  })
})
