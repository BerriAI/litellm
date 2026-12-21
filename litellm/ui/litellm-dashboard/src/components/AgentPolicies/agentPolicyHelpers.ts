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
    .map((entry) => {
      if (typeof entry === "string") return entry;
      if (isRecord(entry) && typeof entry.serverName === "string") return entry.serverName;
      if (isRecord(entry) && typeof entry.serverUrl === "string") return entry.serverUrl;
      return null;
    })
    .filter((item): item is string => Boolean(item));

  const deniedMcpRaw = Array.isArray(claude.deniedMcpServers) ? claude.deniedMcpServers : [];
  const hasWildcardMcpDeny = deniedMcpRaw.some(
    (entry) =>
      entry === "*" || (isRecord(entry) && (entry.serverName === "*" || entry.serverUrl === "*")),
  );
  const blockLocalMcps = claude.allowManagedMcpServersOnly === true || hasWildcardMcpDeny;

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

export function applyGuidedClaudeControls(
  config: Record<string, unknown>,
  controls: GuidedClaudeControls,
): Record<string, unknown> {
  const claude = getHarnessSection(config, "claude_code");
  const permissions: Record<string, unknown> = isRecord(claude.permissions) ? { ...claude.permissions } : {};
  const env: Record<string, unknown> = isRecord(claude.env) ? { ...claude.env } : {};

  if (controls.blockLocalMcps) {
    claude.allowManagedMcpServersOnly = true;
    claude.deniedMcpServers = [{ serverName: "*" }];
  } else {
    delete claude.allowManagedMcpServersOnly;
    if (Array.isArray(claude.deniedMcpServers)) {
      const remaining = claude.deniedMcpServers.filter(
        (entry) =>
          entry !== "*" && !(isRecord(entry) && (entry.serverName === "*" || entry.serverUrl === "*")),
      );
      if (remaining.length > 0) {
        claude.deniedMcpServers = remaining;
      } else {
        delete claude.deniedMcpServers;
      }
    }
  }

  const cleanedServers = controls.allowedMcpGatewayServers.map((s) => s.trim()).filter(Boolean);
  if (cleanedServers.length > 0) {
    claude.allowedMcpServers = cleanedServers.map((serverName) => ({ serverName }));
  } else {
    delete claude.allowedMcpServers;
  }

  if (controls.disableBypassMode) {
    permissions.disableBypassPermissionsMode = "disable";
  } else {
    delete permissions.disableBypassPermissionsMode;
  }

  const cleanedDeniedTools = controls.deniedTools.map((t) => t.trim()).filter(Boolean);
  if (cleanedDeniedTools.length > 0) {
    permissions.deny = cleanedDeniedTools;
  } else {
    delete permissions.deny;
  }

  if (Object.keys(permissions).length > 0) {
    claude.permissions = permissions;
  } else {
    delete claude.permissions;
  }

  if (controls.allowManagedHooksOnly) {
    claude.allowManagedHooksOnly = true;
  } else {
    delete claude.allowManagedHooksOnly;
  }

  const sonnet = controls.defaultSonnetModel.trim();
  if (sonnet) {
    env.ANTHROPIC_DEFAULT_SONNET_MODEL = sonnet;
  } else {
    delete env.ANTHROPIC_DEFAULT_SONNET_MODEL;
  }

  const opus = controls.defaultOpusModel.trim();
  if (opus) {
    env.ANTHROPIC_DEFAULT_OPUS_MODEL = opus;
  } else {
    delete env.ANTHROPIC_DEFAULT_OPUS_MODEL;
  }

  if (Object.keys(env).length > 0) {
    claude.env = env;
  } else {
    delete claude.env;
  }

  const cleanedPlugins = controls.enabledPlugins.map((p) => p.trim()).filter(Boolean);
  if (cleanedPlugins.length > 0) {
    const pluginMap: Record<string, boolean> = {};
    for (const plugin of cleanedPlugins) {
      pluginMap[plugin] = true;
    }
    claude.enabledPlugins = pluginMap;
  } else {
    delete claude.enabledPlugins;
  }

  return setHarnessSection(config, "claude_code", claude);
}

export function toggleLockedPath(lockedKeys: readonly string[], path: string, locked: boolean): string[] {
  const next = new Set(lockedKeys);
  if (locked) {
    next.add(path);
  } else {
    next.delete(path);
  }
  return Array.from(next).sort();
}

export function parseLineList(text: string): string[] {
  return text
    .split(/\r?\n|,/)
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
      return { error: "Policy configuration must be a JSON object." };
    }
    return { value: parsed };
  } catch (err) {
    return { error: err instanceof Error ? err.message : "Invalid JSON." };
  }
}

function getValueAtDotPath(obj: Record<string, unknown>, dotPath: string): unknown {
  const parts = dotPath.split(".");
  let cursor: unknown = obj;
  for (const part of parts) {
    if (!isRecord(cursor) || !(part in cursor)) {
      return undefined;
    }
    cursor = cursor[part];
  }
  return cursor;
}

export function buildProvenanceRows(
  effectiveConfig: Record<string, unknown>,
  provenance: Record<string, KeyProvenance>,
): ProvenanceRow[] {
  return Object.entries(provenance)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([path, entry]) => {
      const value = getValueAtDotPath(effectiveConfig, path);
      let valuePreview = "—";
      if (value !== undefined) {
        const serialized = typeof value === "string" ? value : JSON.stringify(value);
        valuePreview = serialized.length > 80 ? `${serialized.slice(0, 77)}...` : serialized;
      }
      return {
        path,
        valuePreview,
        setBy: entry.set_by,
        lockedBy: entry.locked_by ?? null,
      };
    });
}
