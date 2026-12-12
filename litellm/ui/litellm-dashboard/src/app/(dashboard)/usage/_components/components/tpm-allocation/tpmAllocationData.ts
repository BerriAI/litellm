import type { components } from "@/lib/http/schema";

export type TpmAllocationActivity = components["schemas"]["TpmAllocationActivityResponse"];
export type TpmAllocationModelGroup = components["schemas"]["TpmAllocationModelGroup"];
export type TpmAllocationKeyEntry = components["schemas"]["TpmAllocationKeyEntry"];
export type TpmAllocationTeamEntry = components["schemas"]["TpmAllocationTeamEntry"];

export type TpmAllocationFilter = "all" | "throttled" | "over-allocated" | "underutilized";

export const UNDERUTILIZED_THRESHOLD_OPTIONS = [10, 20, 30, 50] as const;

export const formatTpm = (value: number): string => {
  if (!Number.isFinite(value)) return "0";
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(2)}M`;
  if (value >= 10_000) return `${(value / 1_000).toFixed(1)}K`;
  return Math.round(value).toLocaleString();
};

export const formatPct = (value: number | null | undefined): string => {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${value.toFixed(1)}%`;
};

export const isGroupOverAllocated = (group: TpmAllocationModelGroup): boolean =>
  group.provider_tpm_quota !== null &&
  group.provider_tpm_quota !== undefined &&
  group.total_granted_tpm > group.provider_tpm_quota;

export const keyStatusBadge = (
  entry: TpmAllocationKeyEntry,
): { label: "Throttled" | "Underutilized" | "Healthy"; variant: "destructive" | "secondary" | "outline" } => {
  if (entry.rate_limit_429_count > 0) {
    return { label: "Throttled", variant: "destructive" };
  }
  if (entry.is_underutilized) {
    return { label: "Underutilized", variant: "secondary" };
  }
  return { label: "Healthy", variant: "outline" };
};

export const filterModelGroups = (
  groups: readonly TpmAllocationModelGroup[],
  query: string,
  filter: TpmAllocationFilter,
): readonly TpmAllocationModelGroup[] => {
  const needle = query.trim().toLowerCase();
  return groups.filter((group) => {
    if (filter === "throttled" && group.total_429_count <= 0) return false;
    if (filter === "over-allocated" && !isGroupOverAllocated(group)) return false;
    if (filter === "underutilized" && group.underutilized_key_count <= 0) return false;
    if (needle === "") return true;
    if (group.model_group.toLowerCase().includes(needle)) return true;
    if (group.aliases.some((a) => a.alias.toLowerCase().includes(needle))) return true;
    if (
      group.keys.some(
        (k) =>
          (k.key_alias?.toLowerCase().includes(needle) ?? false) ||
          (k.key_name?.toLowerCase().includes(needle) ?? false) ||
          (k.team_alias?.toLowerCase().includes(needle) ?? false),
      )
    ) {
      return true;
    }
    return group.teams.some((t) => t.team_alias?.toLowerCase().includes(needle) ?? false);
  });
};

export const parseQuotaInput = (raw: string): { valid: true; value: number | null } | { valid: false } => {
  const trimmed = raw.trim();
  if (trimmed === "") return { valid: true, value: null };
  const parsed = Number(trimmed);
  if (!Number.isInteger(parsed) || parsed < 1) return { valid: false };
  return { valid: true, value: parsed };
};
