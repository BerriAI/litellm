import type { AgentPolicyHarness, KeyProvenance } from "./agentPolicyApi";

export interface GuidedClaudeControls {
  blockLocalMcps: boolean;
  allowedMcpGatewayServers: string[];
  disableBypassMode: boolean;
  allowManagedHooksOnly: boolean;
  deniedTools: string[];
  defaultSonnetModel: string;
  defaultOpusModel: string;
  enabledPlugins: string[];
}

export interface ProvenanceRow {
  path: string;
  valuePreview: string;
  setBy: string;
  lockedBy: string | null;
}

export const GUIDED_LOCK_PATHS = {
  mcpAllowlist: "claude_code.allowedMcpServers",
  mcpDenylist: "claude_code.deniedMcpServers",
  mcpManagedOnly: "claude_code.allowManagedMcpServersOnly",
  disableBypassMode: "claude_code.permissions.disableBypassPermissionsMode",
  managedHooksOnly: "claude_code.allowManagedHooksOnly",
  deniedTools: "claude_code.permissions.deny",
  defaultSonnetModel: "claude_code.env.ANTHROPIC_DEFAULT_SONNET_MODEL",
  defaultOpusModel: "claude_code.env.ANTHROPIC_DEFAULT_OPUS_MODEL",
  enabledPlugins: "claude_code.enabledPlugins",
} as const;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function cloneJson<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

function isGuidedServerUrlEntry(entry: unknown): entry is { serverUrl: string } {
  return isRecord(entry) && typeof entry.serverUrl === "string";
}

export function getHarnessSection(
  config: Record<string, unknown>,
  harness: AgentPolicyHarness,
): Record<string, unknown> {
  const section = config[harness];
  return isRecord(section) ? cloneJson(section) : {};
}

export function setHarnessSection(
  config: Record<string, unknown>,
  harness: AgentPolicyHarness,
  section: Record<string, unknown>,
): Record<string, unknown> {
  const next = cloneJson(config);
  if (Object.keys(section).length === 0) {
    delete next[harness];
  } else {
    next[harness] = cloneJson(section);
  }
  return next;
}

export function extractGuidedClaudeControls(config: Record<string, unknown>): GuidedClaudeControls {
  const claude = getHarnessSection(config, "claude_code");
  const permissions = isRecord(claude.permissions) ? claude.permissions : {};
  const env = isRecord(claude.env) ? claude.env : {};

  const allowedMcpRaw = Array.isArray(claude.allowedMcpServers) ? claude.allowedMcpServers : [];
  const allowedMcpGatewayServers = allowedMcpRaw
    .filter(isGuidedServerUrlEntry)
    .map((entry) => entry.serverUrl);

  const blockLocalMcps = claude.allowManagedMcpServersOnly === true;

  const deniedTools = Array.isArray(permissions.deny)
    ? permissions.deny.filter((item): item is string => typeof item === "string")
    : [];

  const enabledPlugins = isRecord(claude.enabledPlugins)
    ? Object.entries(claude.enabledPlugins)
        .filter(([, enabled]) => enabled === true)
        .map(([name]) => name)
    : [];

  return {
    blockLocalMcps,
    allowedMcpGatewayServers,
    disableBypassMode: permissions.disableBypassPermissionsMode === "disable",
    allowManagedHooksOnly: claude.allowManagedHooksOnly === true,
    deniedTools,
    defaultSonnetModel: typeof env.ANTHROPIC_DEFAULT_SONNET_MODEL === "string" ? env.ANTHROPIC_DEFAULT_SONNET_MODEL : "",
    defaultOpusModel: typeof env.ANTHROPIC_DEFAULT_OPUS_MODEL === "string" ? env.ANTHROPIC_DEFAULT_OPUS_MODEL : "",
    enabledPlugins,
  };
}

function applyMcpPatch(claude: Record<string, unknown>, patch: Partial<GuidedClaudeControls>): void {
  if (patch.blockLocalMcps !== undefined) {
    if (patch.blockLocalMcps) {
      claude.allowManagedMcpServersOnly = true;
      if (claude.allowedMcpServers === undefined) {
        claude.allowedMcpServers = [];
      }
    } else {
      delete claude.allowManagedMcpServersOnly;
      if (Array.isArray(claude.allowedMcpServers) && claude.allowedMcpServers.length === 0) {
        delete claude.allowedMcpServers;
      }
    }
  }

  if (patch.allowedMcpGatewayServers !== undefined) {
    const existingRaw = Array.isArray(claude.allowedMcpServers) ? claude.allowedMcpServers : [];
    const preservedNonGuided = existingRaw.filter((entry) => !isGuidedServerUrlEntry(entry));
    const cleanedServers = patch.allowedMcpGatewayServers.map((s) => s.trim()).filter(Boolean);
    const mergedRules = [...preservedNonGuided, ...cleanedServers.map((serverUrl) => ({ serverUrl }))];
    if (mergedRules.length > 0) {
      claude.allowedMcpServers = mergedRules;
    } else if (claude.allowManagedMcpServersOnly === true) {
      claude.allowedMcpServers = [];
    } else {
      delete claude.allowedMcpServers;
    }
  }
}

function applyPermissionsPatch(claude: Record<string, unknown>, patch: Partial<GuidedClaudeControls>): void {
  if (patch.disableBypassMode === undefined && patch.deniedTools === undefined) {
    return;
  }
  const permissions: Record<string, unknown> = isRecord(claude.permissions) ? { ...claude.permissions } : {};
  if (patch.disableBypassMode !== undefined) {
    if (patch.disableBypassMode) {
      permissions.disableBypassPermissionsMode = "disable";
    } else {
      delete permissions.disableBypassPermissionsMode;
    }
  }
  if (patch.deniedTools !== undefined) {
    const cleanedDeniedTools = patch.deniedTools.map((t) => t.trim()).filter(Boolean);
    if (cleanedDeniedTools.length > 0) {
      permissions.deny = cleanedDeniedTools;
    } else {
      delete permissions.deny;
    }
  }
  if (Object.keys(permissions).length > 0) {
    claude.permissions = permissions;
  } else {
    delete claude.permissions;
  }
}

function applyEnvPatch(claude: Record<string, unknown>, patch: Partial<GuidedClaudeControls>): void {
  if (patch.defaultSonnetModel === undefined && patch.defaultOpusModel === undefined) {
    return;
  }
  const env: Record<string, unknown> = isRecord(claude.env) ? { ...claude.env } : {};
  if (patch.defaultSonnetModel !== undefined) {
    const sonnet = patch.defaultSonnetModel.trim();
    if (sonnet) env.ANTHROPIC_DEFAULT_SONNET_MODEL = sonnet;
    else delete env.ANTHROPIC_DEFAULT_SONNET_MODEL;
  }
  if (patch.defaultOpusModel !== undefined) {
    const opus = patch.defaultOpusModel.trim();
    if (opus) env.ANTHROPIC_DEFAULT_OPUS_MODEL = opus;
    else delete env.ANTHROPIC_DEFAULT_OPUS_MODEL;
  }
  if (Object.keys(env).length > 0) {
    claude.env = env;
  } else {
    delete claude.env;
  }
}

function applyPluginsPatch(claude: Record<string, unknown>, patch: Partial<GuidedClaudeControls>): void {
  if (patch.enabledPlugins === undefined) {
    return;
  }
  const existingPlugins: Record<string, unknown> = isRecord(claude.enabledPlugins) ? { ...claude.enabledPlugins } : {};
  const nextPlugins: Record<string, unknown> = {};
  for (const [name, value] of Object.entries(existingPlugins)) {
    if (value !== true) {
      nextPlugins[name] = value;
    }
  }
  for (const plugin of patch.enabledPlugins.map((p) => p.trim()).filter(Boolean)) {
    nextPlugins[plugin] = true;
  }
  if (Object.keys(nextPlugins).length > 0) {
    claude.enabledPlugins = nextPlugins;
  } else {
    delete claude.enabledPlugins;
  }
}

export function applyGuidedClaudeControls(
  config: Record<string, unknown>,
  patch: Partial<GuidedClaudeControls>,
): Record<string, unknown> {
  const claude = getHarnessSection(config, "claude_code");
  applyMcpPatch(claude, patch);
  applyPermissionsPatch(claude, patch);
  if (patch.allowManagedHooksOnly !== undefined) {
    if (patch.allowManagedHooksOnly) claude.allowManagedHooksOnly = true;
    else delete claude.allowManagedHooksOnly;
  }
  applyEnvPatch(claude, patch);
  applyPluginsPatch(claude, patch);
  return setHarnessSection(config, "claude_code", claude);
}

export function toggleLockedPath(lockedKeys: readonly string[], path: string, lock: boolean): string[] {
  const cleaned = lockedKeys.map((k) => k.trim()).filter(Boolean);
  if (lock) {
    return cleaned.includes(path) ? cleaned : [...cleaned, path].sort();
  }
  return cleaned.filter((k) => k !== path);
}

export function parseLineList(raw: string): string[] {
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

export function parseHarnessJsonInput(raw: string): { value?: Record<string, unknown>; error?: string } {
  const trimmed = raw.trim();
  if (!trimmed) {
    return { value: {} };
  }
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (!isRecord(parsed)) {
      return { error: "Harness config must be a JSON object." };
    }
    return { value: parsed };
  } catch (err) {
    return { error: err instanceof Error ? err.message : "Invalid JSON." };
  }
}

function getAtPath(obj: unknown, dotPath: string): unknown {
  const parts = dotPath.split(".");
  let current: unknown = obj;
  for (const part of parts) {
    if (!isRecord(current) || !(part in current)) {
      return undefined;
    }
    current = current[part];
  }
  return current;
}

function formatValuePreview(value: unknown): string {
  if (value === undefined) return "—";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

export function buildProvenanceRows(
  effectiveConfig: Record<string, unknown>,
  provenance: Record<string, KeyProvenance>,
): ProvenanceRow[] {
  return Object.entries(provenance)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([path, entry]) => ({
      path,
      valuePreview: formatValuePreview(getAtPath(effectiveConfig, path)),
      setBy: entry.set_by,
      lockedBy: entry.locked_by ?? null,
    }));
}
