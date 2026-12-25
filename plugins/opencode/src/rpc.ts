import { Rpc } from "@opencode/plugin/rpc"

const statusOutputSchema = {
  type: "object",
  properties: {
    enabled: { type: "boolean" },
    mode: { type: "string" },
    headlessAction: { type: "string" },
    guardToolOutputs: { type: "boolean" },
    binary: { type: "string" },
    engine: { type: "string" },
    engineError: { type: "string" },
    interactiveClients: { type: "number" },
    fpAllowlistCount: { type: "number" },
    stats: {
      type: "object",
      properties: {
        promptsScanned: { type: "number" },
        toolsScanned: { type: "number" },
        secretsDetected: { type: "number" },
        redacted: { type: "number" },
        blocked: { type: "number" },
        falsePositivesAllowed: { type: "number" },
      },
      required: [
        "promptsScanned",
        "toolsScanned",
        "secretsDetected",
        "redacted",
        "blocked",
        "falsePositivesAllowed",
      ],
    },
  },
  required: [
    "enabled",
    "mode",
    "headlessAction",
    "guardToolOutputs",
    "binary",
    "engine",
    "interactiveClients",
    "fpAllowlistCount",
    "stats",
  ],
} as const

const reviewFindingSchema = {
  type: "object",
  properties: {
    label: { type: "string" },
    severity: { type: "string" },
    line: { type: "number" },
    charLength: { type: "number" },
    snippet: { type: "string" },
    afterHint: { type: "string" },
  },
  required: ["label", "severity", "charLength", "snippet"],
} as const

const reviewSchema = {
  type: "object",
  properties: {
    requestId: { type: "string" },
    sessionID: { type: "string" },
    kind: { type: "string" },
    target: { type: "string" },
    summary: { type: "string" },
    message: { type: "string" },
    hasSpans: { type: "boolean" },
    findings: { type: "array", items: reviewFindingSchema },
    totalFindings: { type: "number" },
  },
  required: ["requestId", "sessionID", "kind", "target", "summary", "message", "hasSpans"],
} as const

export const LacunaRpc = Rpc.define({
  id: "lacuna",
  methods: {
    status: {
      input: { type: "object", additionalProperties: false },
      output: statusOutputSchema,
    },
    configure: {
      input: {
        type: "object",
        properties: {
          enabled: { type: "boolean" },
          mode: { type: "string", enum: ["ask", "redact", "block"] },
          headlessAction: { type: "string", enum: ["block", "redact"] },
          guardToolOutputs: { type: "boolean" },
          resetFalsePositives: { type: "boolean" },
        },
        additionalProperties: false,
      },
      output: statusOutputSchema,
    },
    registerUi: {
      input: {
        type: "object",
        properties: {
          clientId: { type: "string" },
          surface: { type: "string" },
        },
        required: ["clientId", "surface"],
        additionalProperties: false,
      },
      output: statusOutputSchema,
    },
    unregisterUi: {
      input: {
        type: "object",
        properties: {
          clientId: { type: "string" },
        },
        required: ["clientId"],
        additionalProperties: false,
      },
      output: {
        type: "object",
        properties: { ok: { type: "boolean" } },
        required: ["ok"],
        additionalProperties: false,
      },
    },
    listPending: {
      input: { type: "object", additionalProperties: false },
      output: {
        type: "object",
        properties: {
          items: { type: "array", items: reviewSchema },
        },
        required: ["items"],
        additionalProperties: false,
      },
    },
    resolveReview: {
      input: {
        type: "object",
        properties: {
          requestId: { type: "string" },
          decision: { type: "string", enum: ["redact", "allow", "block"] },
        },
        required: ["requestId", "decision"],
        additionalProperties: false,
      },
      output: {
        type: "object",
        properties: { resolved: { type: "boolean" } },
        required: ["resolved"],
        additionalProperties: false,
      },
    },
  },
  events: {
    reviewRequested: {
      schema: reviewSchema,
    },
    statusChanged: {
      schema: statusOutputSchema,
    },
  },
})
