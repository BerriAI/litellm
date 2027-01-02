import type { StoredAgentPolicy } from "./agentPolicyApi";
import { getHarnessSection, setHarnessSection } from "./agentPolicyHelpers";

export type PolicyRuleKind = "boolean" | "enum" | "list" | "string";

export type PolicyRuleId =
  | "mcpGatewayOnly"
  | "disableBypassMode"
  | "defaultMode"
  | "deniedTools"
  | "enabledPlugins"
  | "defaultSonnetModel"
  | "allowManagedHooksOnly"
  | "allowedMcpGatewayServers"
  | "defaultOpusModel";

export type PolicyRuleValue = boolean | string | string[] | undefined;

export interface PolicyRuleDefinition {
  id: PolicyRuleId;
  title: string;
  kind: PolicyRuleKind;
  additive: boolean;
  core: boolean;
  lockPath: string;
  harnesses: readonly "Claude Code"[];
  enumOptions?: readonly { value: string; label: string }[];
  placeholder?: string;
}

export interface PolicyRuleException {
  scopeType: "org" | "team" | "user";
  scopeId: string;
  label: string;
  value: PolicyRuleValue;
  locked: boolean;
}

export interface PolicyRuleSummary {
  rule: PolicyRuleDefinition;
  globalValue: PolicyRuleValue;
  globalLocked: boolean;
  exceptions: PolicyRuleException[];
  hasAnyConfig: boolean;
}

export interface ScopeTeamOption {
  team_id: string;
  team_alias?: string | null;
  organization_id?: string | null;
}

export const POLICY_RULES: readonly PolicyRuleDefinition[] = [
  {
    id: "mcpGatewayOnly",
    title: "Gateway-only MCP servers",
    kind: "boolean",
    additive: false,
    core: true,
    lockPath: "claude_code.allowManagedMcpServersOnly",
    harnesses: ["Claude Code"],
  },
  {
    id: "disableBypassMode",
    title: "Disable bypass (YOLO) mode",
    kind: "boolean",
    additive: false,
    core: true,
    lockPath: "claude_code.permissions.disableBypassPermissionsMode",
    harnesses: ["Claude Code"],
  },
  {
    id: "defaultMode",
    title: "Default permission mode",
    kind: "enum",
    additive: false,
    core: true,
    lockPath: "claude_code.permissions.defaultMode",
    harnesses: ["Claude Code"],
    enumOptions: [
      { value: "", label: "Not set (agent default)" },
      { value: "default", label: "Ask before edits & commands (default)" },
      { value: "acceptEdits", label: "Auto-accept file edits (acceptEdits)" },
      { value: "plan", label: "Plan-only read mode (plan)" },
      { value: "dontAsk", label: "Only pre-approved tools (dontAsk)" },
    ],
  },
  {
    id: "deniedTools",
    title: "Blocked tools & commands",
    kind: "list",
    additive: true,
    core: true,
    lockPath: "claude_code.permissions.deny",
    harnesses: ["Claude Code"],
    placeholder: "Bash(rm -rf *)\nBash(curl *)\nWebFetch",
  },
  {
    id: "enabledPlugins",
    title: "Required plugins & skills",
    kind: "list",
    additive: true,
    core: true,
    lockPath: "claude_code.enabledPlugins",
    harnesses: ["Claude Code"],
    placeholder: "security-review@company-marketplace\ncompany-skills@internal",
  },
  {
    id: "defaultSonnetModel",
    title: "Default coding model",
    kind: "string",
    additive: false,
    core: true,
    lockPath: "claude_code.env.ANTHROPIC_DEFAULT_SONNET_MODEL",
    harnesses: ["Claude Code"],
    placeholder: "claude-sonnet-4-5",
  },
  {
    id: "allowManagedHooksOnly",
    title: "Managed hooks only",
    kind: "boolean",
    additive: false,
    core: false,
    lockPath: "claude_code.allowManagedHooksOnly",
    harnesses: ["Claude Code"],
  },
  {
    id: "allowedMcpGatewayServers",
    title: "Allowed gateway MCP servers",
    kind: "list",
    additive: true,
    core: false,
    lockPath: "claude_code.allowedMcpServers",
    harnesses: ["Claude Code"],
    placeholder: "https://litellm.example.com/mcp/github\nhttps://litellm.example.com/mcp/linear",
  },
  {
    id: "defaultOpusModel",
    title: "Default high-tier (Opus) model",
    kind: "string",
    additive: false,
    core: false,
    lockPath: "claude_code.env.ANTHROPIC_DEFAULT_OPUS_MODEL",
    harnesses: ["Claude Code"],
    placeholder: "claude-opus-4-1",
  },
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isServerUrlEntry(entry: unknown): entry is { serverUrl: string } {
  return isRecord(entry) && typeof entry.serverUrl === "string";
}

function readNonEmptyString(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value : undefined;
}

function readBoolean(value: unknown): boolean | undefined {
  return typeof value === "boolean" ? value : undefined;
}

function readNonEmptyStringList(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const items = value.filter((item): item is string => typeof item === "string" && Boolean(item.trim()));
  return items.length > 0 ? items : undefined;
}

const RULE_EXTRACTORS: Record<
  PolicyRuleId,
  (claude: Record<string, unknown>, perms: Record<string, unknown>, env: Record<string, unknown>) => PolicyRuleValue
> = {
  mcpGatewayOnly: (claude) => readBoolean(claude.allowManagedMcpServersOnly),
  disableBypassMode: (_claude, perms) => {
    if (perms.disableBypassPermissionsMode === "disable") return true;
    if (typeof perms.disableBypassPermissionsMode === "string") return false;
    return undefined;
  },
  defaultMode: (_claude, perms) => readNonEmptyString(perms.defaultMode),
  deniedTools: (_claude, perms) => readNonEmptyStringList(perms.deny),
  enabledPlugins: (claude) => {
    if (!isRecord(claude.enabledPlugins)) return undefined;
    const items = Object.entries(claude.enabledPlugins)
      .filter(([, enabled]) => enabled === true)
      .map(([name]) => name);
    return items.length > 0 ? items : undefined;
  },
  defaultSonnetModel: (_claude, _perms, env) => readNonEmptyString(env.ANTHROPIC_DEFAULT_SONNET_MODEL),
  allowManagedHooksOnly: (claude) => readBoolean(claude.allowManagedHooksOnly),
  allowedMcpGatewayServers: (claude) => {
    if (!Array.isArray(claude.allowedMcpServers)) return undefined;
    const items = claude.allowedMcpServers.filter(isServerUrlEntry).map((e) => e.serverUrl);
    return items.length > 0 ? items : undefined;
  },
  defaultOpusModel: (_claude, _perms, env) => readNonEmptyString(env.ANTHROPIC_DEFAULT_OPUS_MODEL),
};

export function extractRuleValue(config: Record<string, unknown>, ruleId: PolicyRuleId): PolicyRuleValue {
  const claude = getHarnessSection(config, "claude_code");
  const permissions = isRecord(claude.permissions) ? claude.permissions : {};
  const env = isRecord(claude.env) ? claude.env : {};
  return RULE_EXTRACTORS[ruleId](claude, permissions, env);
}

function mutateSubRecord(
  parent: Record<string, unknown>,
  key: string,
  mutate: (child: Record<string, unknown>) => void,
): void {
  const child: Record<string, unknown> = isRecord(parent[key]) ? { ...(parent[key] as Record<string, unknown>) } : {};
  mutate(child);
  if (Object.keys(child).length > 0) parent[key] = child;
  else delete parent[key];
}

function trimStringList(value: PolicyRuleValue): string[] {
  return Array.isArray(value) ? value.map((s) => s.trim()).filter(Boolean) : [];
}

function writeOptionalString(target: Record<string, unknown>, key: string, value: PolicyRuleValue): void {
  const trimmed = typeof value === "string" ? value.trim() : "";
  if (trimmed) target[key] = trimmed;
  else delete target[key];
}

const RULE_PATCHERS: Record<PolicyRuleId, (claude: Record<string, unknown>, value: PolicyRuleValue) => void> = {
  mcpGatewayOnly: (claude, value) => {
    if (typeof value === "boolean") {
      claude.allowManagedMcpServersOnly = value;
      if (value && claude.allowedMcpServers === undefined) {
        claude.allowedMcpServers = [];
      } else if (!value && Array.isArray(claude.allowedMcpServers) && claude.allowedMcpServers.length === 0) {
        delete claude.allowedMcpServers;
      }
    } else {
      const wasManagedOnly = claude.allowManagedMcpServersOnly === true;
      delete claude.allowManagedMcpServersOnly;
      if (wasManagedOnly && Array.isArray(claude.allowedMcpServers) && claude.allowedMcpServers.length === 0) {
        delete claude.allowedMcpServers;
      }
    }
  },
  disableBypassMode: (claude, value) => {
    mutateSubRecord(claude, "permissions", (perms) => {
      if (value === true) perms.disableBypassPermissionsMode = "disable";
      else if (value === false) perms.disableBypassPermissionsMode = "allow";
      else delete perms.disableBypassPermissionsMode;
    });
  },
  defaultMode: (claude, value) => {
    mutateSubRecord(claude, "permissions", (perms) => writeOptionalString(perms, "defaultMode", value));
  },
  deniedTools: (claude, value) => {
    mutateSubRecord(claude, "permissions", (perms) => {
      const list = trimStringList(value);
      if (list.length > 0) perms.deny = list;
      else delete perms.deny;
    });
  },
  enabledPlugins: (claude, value) => {
    const existing: Record<string, unknown> = isRecord(claude.enabledPlugins) ? { ...claude.enabledPlugins } : {};
    const next: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(existing)) {
      if (v !== true) next[k] = v;
    }
    for (const name of trimStringList(value)) next[name] = true;
    if (Object.keys(next).length > 0) claude.enabledPlugins = next;
    else delete claude.enabledPlugins;
  },
  defaultSonnetModel: (claude, value) => {
    mutateSubRecord(claude, "env", (env) => writeOptionalString(env, "ANTHROPIC_DEFAULT_SONNET_MODEL", value));
  },
  allowManagedHooksOnly: (claude, value) => {
    if (typeof value === "boolean") claude.allowManagedHooksOnly = value;
    else delete claude.allowManagedHooksOnly;
  },
  allowedMcpGatewayServers: (claude, value) => {
    const existingRaw = Array.isArray(claude.allowedMcpServers) ? claude.allowedMcpServers : [];
    const preserved = existingRaw.filter((entry) => !isServerUrlEntry(entry));
    const merged = [...preserved, ...trimStringList(value).map((serverUrl) => ({ serverUrl }))];
    if (merged.length > 0) claude.allowedMcpServers = merged;
    else if (claude.allowManagedMcpServersOnly === true) claude.allowedMcpServers = [];
    else delete claude.allowedMcpServers;
  },
  defaultOpusModel: (claude, value) => {
    mutateSubRecord(claude, "env", (env) => writeOptionalString(env, "ANTHROPIC_DEFAULT_OPUS_MODEL", value));
  },
};

export function patchRuleValue(
  config: Record<string, unknown>,
  ruleId: PolicyRuleId,
  value: PolicyRuleValue,
): Record<string, unknown> {
  const claude = getHarnessSection(config, "claude_code");
  RULE_PATCHERS[ruleId](claude, value);
  return setHarnessSection(config, "claude_code", claude);
}

function formatBooleanHeadline(value: PolicyRuleValue, onText: string, offText: string, unsetText: string): string {
  if (value === true) return onText;
  if (value === false) return offText;
  return unsetText;
}

function formatListPreview(value: PolicyRuleValue, maxItems: number): { list: string[]; text: string } {
  const list = Array.isArray(value) ? value : [];
  const preview = list.slice(0, maxItems).join(", ");
  const more = list.length > maxItems ? ` (+${list.length - maxItems} more)` : "";
  return { list, text: `${preview}${more}` };
}

const RULE_HEADLINES: Record<PolicyRuleId, (value: PolicyRuleValue) => string> = {
  mcpGatewayOnly: (v) =>
    formatBooleanHeadline(
      v,
      "Only MCP servers on the LiteLLM gateway.",
      "Developers can connect local or unmanaged MCP servers.",
      "MCP server access is not restricted.",
    ),
  disableBypassMode: (v) =>
    formatBooleanHeadline(
      v,
      "Bypass permissions (YOLO) mode is disabled for everyone.",
      "Bypass permissions (YOLO) mode is allowed.",
      "Bypass permissions (YOLO) mode is not restricted.",
    ),
  defaultMode: (v) =>
    typeof v === "string" && v
      ? `Default permission mode is ${v}.`
      : "Default permission mode uses the agent's built-in default.",
  deniedTools: (v) => {
    const { list, text } = formatListPreview(v, 3);
    return list.length === 0 ? "No tools or shell commands are blocked globally." : `Blocked everywhere: ${text}.`;
  },
  enabledPlugins: (v) => {
    const { list, text } = formatListPreview(v, 2);
    return list.length === 0 ? "No plugins or skills are required globally." : `Required plugins: ${text}.`;
  },
  defaultSonnetModel: (v) =>
    typeof v === "string" && v ? `Default coding model is ${v}.` : "Default coding model is not pinned.",
  allowManagedHooksOnly: (v) =>
    formatBooleanHeadline(
      v,
      "Only admin-managed hooks can run.",
      "Developers can register local hooks.",
      "Hook execution is not restricted.",
    ),
  allowedMcpGatewayServers: (v) => {
    const list = Array.isArray(v) ? v : [];
    if (list.length === 0) return "No gateway MCP server URLs are listed.";
    return `${list.length} approved gateway MCP server${list.length === 1 ? "" : "s"} configured.`;
  },
  defaultOpusModel: (v) =>
    typeof v === "string" && v
      ? `Default high-tier (Opus) model is ${v}.`
      : "Default high-tier (Opus) model is not pinned.",
};

export function formatRuleHeadline(ruleId: PolicyRuleId, value: PolicyRuleValue): string {
  return RULE_HEADLINES[ruleId](value);
}

export function formatExceptionLine(rule: PolicyRuleDefinition, exc: PolicyRuleException): string {
  if (rule.additive) {
    const list = Array.isArray(exc.value) ? exc.value : [];
    const preview = list.slice(0, 2).join(", ");
    const more = list.length > 2 ? ` (+${list.length - 2})` : "";
    if (rule.id === "deniedTools") return `${exc.label} also blocks ${preview}${more}`;
    if (rule.id === "enabledPlugins") return `${exc.label} also enables ${preview}${more}`;
    return `${exc.label} also allows ${preview}${more}`;
  }

  switch (rule.id) {
    case "mcpGatewayOnly":
      return exc.value === true
        ? `Except ${exc.label} requires gateway-only MCP`
        : `Except ${exc.label} allows local MCP servers`;
    case "disableBypassMode":
      return exc.value === true ? `Except ${exc.label} disables YOLO mode` : `Except ${exc.label} allows YOLO mode`;
    case "allowManagedHooksOnly":
      return exc.value === true
        ? `Except ${exc.label} requires managed hooks only`
        : `Except ${exc.label} allows local hooks`;
    default:
      return `Except ${exc.label} uses ${String(exc.value ?? "")}`;
  }
}

export function resolveScopeLabel(
  scopeType: "org" | "team" | "user",
  scopeId: string,
  teams: readonly ScopeTeamOption[],
): string {
  if (scopeType === "team") {
    const match = teams.find((t) => t.team_id === scopeId);
    return match?.team_alias || scopeId;
  }
  if (scopeType === "org") return `Org: ${scopeId}`;
  return `User: ${scopeId}`;
}

export function projectRuleSummaries(
  policies: readonly StoredAgentPolicy[],
  teams: readonly ScopeTeamOption[],
): PolicyRuleSummary[] {
  const globalPolicy = policies.find((p) => p.scope_type === "global");
  const childPolicies = policies.filter((p) => p.scope_type !== "global");

  return POLICY_RULES.map((rule) => {
    const globalValue = globalPolicy ? extractRuleValue(globalPolicy.config, rule.id) : undefined;
    const globalLocked = Boolean(globalPolicy?.locked_keys.includes(rule.lockPath));
    const exceptions: PolicyRuleException[] = [];

    for (const policy of childPolicies) {
      if (policy.scope_type !== "org" && policy.scope_type !== "team" && policy.scope_type !== "user") {
        continue;
      }
      const value = extractRuleValue(policy.config, rule.id);
      if (value === undefined) continue;
      const excItem: PolicyRuleException = {
        scopeType: policy.scope_type,
        scopeId: policy.scope_id,
        label: resolveScopeLabel(policy.scope_type, policy.scope_id, teams),
        value,
        locked: policy.locked_keys.includes(rule.lockPath),
      };
      exceptions.push(excItem);
    }

    return {
      rule,
      globalValue,
      globalLocked,
      exceptions,
      hasAnyConfig: globalValue !== undefined || exceptions.length > 0,
    };
  });
}

export function hasCustomNativeKeys(config: Record<string, unknown>): boolean {
  const claude = getHarnessSection(config, "claude_code");
  const knownTop = new Set([
    "allowManagedMcpServersOnly",
    "allowedMcpServers",
    "allowManagedHooksOnly",
    "permissions",
    "env",
    "enabledPlugins",
  ]);
  for (const key of Object.keys(claude)) {
    if (!knownTop.has(key)) return true;
  }
  if (isRecord(claude.permissions)) {
    for (const key of Object.keys(claude.permissions)) {
      if (key !== "disableBypassPermissionsMode" && key !== "defaultMode" && key !== "deny") {
        return true;
      }
    }
  }
  if (isRecord(claude.env)) {
    for (const key of Object.keys(claude.env)) {
      if (key !== "ANTHROPIC_DEFAULT_SONNET_MODEL" && key !== "ANTHROPIC_DEFAULT_OPUS_MODEL") {
        return true;
      }
    }
  }
  return Boolean(config.codex && isRecord(config.codex) && Object.keys(config.codex).length > 0);
}
