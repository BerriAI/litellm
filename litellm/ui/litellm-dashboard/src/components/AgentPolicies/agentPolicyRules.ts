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

export function extractRuleValue(config: Record<string, unknown>, ruleId: PolicyRuleId): PolicyRuleValue {
  const claude = getHarnessSection(config, "claude_code");
  const permissions = isRecord(claude.permissions) ? claude.permissions : {};
  const env = isRecord(claude.env) ? claude.env : {};

  switch (ruleId) {
    case "mcpGatewayOnly":
      return typeof claude.allowManagedMcpServersOnly === "boolean" ? claude.allowManagedMcpServersOnly : undefined;
    case "disableBypassMode":
      if (permissions.disableBypassPermissionsMode === "disable") return true;
      if (typeof permissions.disableBypassPermissionsMode === "string") return false;
      return undefined;
    case "defaultMode":
      return typeof permissions.defaultMode === "string" && permissions.defaultMode.trim()
        ? permissions.defaultMode
        : undefined;
    case "deniedTools": {
      if (!Array.isArray(permissions.deny)) return undefined;
      const items = permissions.deny.filter((item): item is string => typeof item === "string" && Boolean(item.trim()));
      return items.length > 0 ? items : undefined;
    }
    case "enabledPlugins": {
      if (!isRecord(claude.enabledPlugins)) return undefined;
      const items = Object.entries(claude.enabledPlugins)
        .filter(([, enabled]) => enabled === true)
        .map(([name]) => name);
      return items.length > 0 ? items : undefined;
    }
    case "defaultSonnetModel":
      return typeof env.ANTHROPIC_DEFAULT_SONNET_MODEL === "string" && env.ANTHROPIC_DEFAULT_SONNET_MODEL.trim()
        ? env.ANTHROPIC_DEFAULT_SONNET_MODEL
        : undefined;
    case "allowManagedHooksOnly":
      return typeof claude.allowManagedHooksOnly === "boolean" ? claude.allowManagedHooksOnly : undefined;
    case "allowedMcpGatewayServers": {
      if (!Array.isArray(claude.allowedMcpServers)) return undefined;
      const items = claude.allowedMcpServers.filter(isServerUrlEntry).map((e) => e.serverUrl);
      return items.length > 0 ? items : undefined;
    }
    case "defaultOpusModel":
      return typeof env.ANTHROPIC_DEFAULT_OPUS_MODEL === "string" && env.ANTHROPIC_DEFAULT_OPUS_MODEL.trim()
        ? env.ANTHROPIC_DEFAULT_OPUS_MODEL
        : undefined;
  }
}

export function patchRuleValue(
  config: Record<string, unknown>,
  ruleId: PolicyRuleId,
  value: PolicyRuleValue,
): Record<string, unknown> {
  const claude = getHarnessSection(config, "claude_code");

  const writePermissions = (mutate: (perms: Record<string, unknown>) => void) => {
    const perms: Record<string, unknown> = isRecord(claude.permissions) ? { ...claude.permissions } : {};
    mutate(perms);
    if (Object.keys(perms).length > 0) claude.permissions = perms;
    else delete claude.permissions;
  };

  const writeEnv = (mutate: (env: Record<string, unknown>) => void) => {
    const env: Record<string, unknown> = isRecord(claude.env) ? { ...claude.env } : {};
    mutate(env);
    if (Object.keys(env).length > 0) claude.env = env;
    else delete claude.env;
  };

  switch (ruleId) {
    case "mcpGatewayOnly":
      if (typeof value === "boolean") {
        claude.allowManagedMcpServersOnly = value;
        if (value && claude.allowedMcpServers === undefined) {
          claude.allowedMcpServers = [];
        } else if (!value && Array.isArray(claude.allowedMcpServers) && claude.allowedMcpServers.length === 0) {
          delete claude.allowedMcpServers;
        }
      } else {
        delete claude.allowManagedMcpServersOnly;
        if (Array.isArray(claude.allowedMcpServers) && claude.allowedMcpServers.length === 0) {
          delete claude.allowedMcpServers;
        }
      }
      break;
    case "disableBypassMode":
      writePermissions((perms) => {
        if (value === true) perms.disableBypassPermissionsMode = "disable";
        else if (value === false) perms.disableBypassPermissionsMode = "allow";
        else delete perms.disableBypassPermissionsMode;
      });
      break;
    case "defaultMode":
      writePermissions((perms) => {
        const trimmed = typeof value === "string" ? value.trim() : "";
        if (trimmed) perms.defaultMode = trimmed;
        else delete perms.defaultMode;
      });
      break;
    case "deniedTools":
      writePermissions((perms) => {
        const list = Array.isArray(value) ? value.map((s) => s.trim()).filter(Boolean) : [];
        if (list.length > 0) perms.deny = list;
        else delete perms.deny;
      });
      break;
    case "enabledPlugins": {
      const existing: Record<string, unknown> = isRecord(claude.enabledPlugins) ? { ...claude.enabledPlugins } : {};
      const next: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(existing)) {
        if (v !== true) next[k] = v;
      }
      const list = Array.isArray(value) ? value.map((s) => s.trim()).filter(Boolean) : [];
      for (const name of list) next[name] = true;
      if (Object.keys(next).length > 0) claude.enabledPlugins = next;
      else delete claude.enabledPlugins;
      break;
    }
    case "defaultSonnetModel":
      writeEnv((env) => {
        const trimmed = typeof value === "string" ? value.trim() : "";
        if (trimmed) env.ANTHROPIC_DEFAULT_SONNET_MODEL = trimmed;
        else delete env.ANTHROPIC_DEFAULT_SONNET_MODEL;
      });
      break;
    case "allowManagedHooksOnly":
      if (typeof value === "boolean") claude.allowManagedHooksOnly = value;
      else delete claude.allowManagedHooksOnly;
      break;
    case "allowedMcpGatewayServers": {
      const existingRaw = Array.isArray(claude.allowedMcpServers) ? claude.allowedMcpServers : [];
      const preserved = existingRaw.filter((entry) => !isServerUrlEntry(entry));
      const list = Array.isArray(value) ? value.map((s) => s.trim()).filter(Boolean) : [];
      const merged = [...preserved, ...list.map((serverUrl) => ({ serverUrl }))];
      if (merged.length > 0) claude.allowedMcpServers = merged;
      else if (claude.allowManagedMcpServersOnly === true) claude.allowedMcpServers = [];
      else delete claude.allowedMcpServers;
      break;
    }
    case "defaultOpusModel":
      writeEnv((env) => {
        const trimmed = typeof value === "string" ? value.trim() : "";
        if (trimmed) env.ANTHROPIC_DEFAULT_OPUS_MODEL = trimmed;
        else delete env.ANTHROPIC_DEFAULT_OPUS_MODEL;
      });
      break;
  }

  return setHarnessSection(config, "claude_code", claude);
}

export function formatRuleHeadline(ruleId: PolicyRuleId, value: PolicyRuleValue): string {
  switch (ruleId) {
    case "mcpGatewayOnly":
      if (value === true) return "Only MCP servers on the LiteLLM gateway.";
      if (value === false) return "Developers can connect local or unmanaged MCP servers.";
      return "MCP server access is not restricted.";
    case "disableBypassMode":
      if (value === true) return "Bypass permissions (YOLO) mode is disabled for everyone.";
      if (value === false) return "Bypass permissions (YOLO) mode is allowed.";
      return "Bypass permissions (YOLO) mode is not restricted.";
    case "defaultMode":
      if (typeof value === "string" && value) {
        return `Default permission mode is ${value}.`;
      }
      return "Default permission mode uses the agent's built-in default.";
    case "deniedTools": {
      const list = Array.isArray(value) ? value : [];
      if (list.length === 0) return "No tools or shell commands are blocked globally.";
      const preview = list.slice(0, 3).join(", ");
      const more = list.length > 3 ? ` (+${list.length - 3} more)` : "";
      return `Blocked everywhere: ${preview}${more}.`;
    }
    case "enabledPlugins": {
      const list = Array.isArray(value) ? value : [];
      if (list.length === 0) return "No plugins or skills are required globally.";
      const preview = list.slice(0, 2).join(", ");
      const more = list.length > 2 ? ` (+${list.length - 2} more)` : "";
      return `Required plugins: ${preview}${more}.`;
    }
    case "defaultSonnetModel":
      if (typeof value === "string" && value) return `Default coding model is ${value}.`;
      return "Default coding model is not pinned.";
    case "allowManagedHooksOnly":
      if (value === true) return "Only admin-managed hooks can run.";
      if (value === false) return "Developers can register local hooks.";
      return "Hook execution is not restricted.";
    case "allowedMcpGatewayServers": {
      const list = Array.isArray(value) ? value : [];
      if (list.length === 0) return "No gateway MCP server URLs are listed.";
      return `${list.length} approved gateway MCP server${list.length === 1 ? "" : "s"} configured.`;
    }
    case "defaultOpusModel":
      if (typeof value === "string" && value) return `Default high-tier (Opus) model is ${value}.`;
      return "Default high-tier (Opus) model is not pinned.";
  }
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
      exceptions.push({
        scopeType: policy.scope_type,
        scopeId: policy.scope_id,
        label: resolveScopeLabel(policy.scope_type, policy.scope_id, teams),
        value,
        locked: policy.locked_keys.includes(rule.lockPath),
      });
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
