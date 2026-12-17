import type { KeyResponse } from "@/components/key_team_helpers/key_list";
import type { Team } from "@/components/key_team_helpers/key_list";
import { isUserTeamAdminForSingleTeam } from "@/utils/roles";

const WILDCARD_MODELS = new Set(["all-proxy-models", "all-team-models"]);

export const MAX_WORKSPACE_MODELS = 6;
export const MAX_WORKSPACE_KEYS = 5;
export const MAX_WORKSPACE_TEAMS = 4;

export interface AccessibleModelItem {
  name: string;
  teamNames: string[];
}

export interface WorkspaceKeyItem {
  id: string;
  displayName: string;
  maskedKey: string | null;
  teamName: string | null;
  spend: number;
  maxBudget: number | null;
}

export interface WorkspaceTeamItem {
  teamId: string;
  teamName: string;
  isTeamAdmin: boolean;
  hasAllProxyModels: boolean;
  modelCount: number;
  spend: number;
  maxBudget: number | null;
}

export function formatUsd(amount: number | null | undefined): string {
  const safe = typeof amount === "number" && Number.isFinite(amount) ? amount : 0;
  return `$${safe.toFixed(2)}`;
}

export function formatSpendBudget(spend: number | null | undefined, maxBudget: number | null | undefined): string {
  const spendText = formatUsd(spend);
  if (typeof maxBudget === "number" && Number.isFinite(maxBudget)) {
    return `${spendText} / ${formatUsd(maxBudget)}`;
  }
  return spendText;
}

export function deriveAccessibleModels(
  userModels: readonly string[] | undefined,
  teams: readonly Team[] | undefined,
): AccessibleModelItem[] {
  const teamModelMap = new Map<string, Set<string>>();
  let hasWildcardTeam = false;

  for (const team of teams ?? []) {
    const teamLabel = team.team_alias?.trim() || team.team_id;
    for (const model of team.models ?? []) {
      const normalized = model?.trim();
      if (!normalized) continue;
      if (WILDCARD_MODELS.has(normalized)) {
        hasWildcardTeam = true;
        continue;
      }
      const existing = teamModelMap.get(normalized) ?? new Set<string>();
      existing.add(teamLabel);
      teamModelMap.set(normalized, existing);
    }
  }

  const ordered: AccessibleModelItem[] = [];
  const seen = new Set<string>();

  for (const [name, teamSet] of teamModelMap.entries()) {
    seen.add(name);
    ordered.push({ name, teamNames: Array.from(teamSet) });
  }

  if (ordered.length === 0 || hasWildcardTeam) {
    for (const rawModel of userModels ?? []) {
      const name = rawModel?.trim();
      if (!name || WILDCARD_MODELS.has(name) || seen.has(name)) continue;
      seen.add(name);
      ordered.push({ name, teamNames: [] });
    }
  }

  return ordered;
}

export function summarizeWorkspaceKeys(
  keys: readonly KeyResponse[] | undefined,
  teams: readonly Team[] | undefined,
): WorkspaceKeyItem[] {
  const teamAliasById = new Map<string, string>();
  for (const team of teams ?? []) {
    if (team.team_id) {
      teamAliasById.set(team.team_id, team.team_alias?.trim() || team.team_id);
    }
  }

  return (keys ?? []).slice(0, MAX_WORKSPACE_KEYS).map((key, index) => {
    const alias = key.key_alias?.trim();
    const masked = key.key_name?.trim() || null;
    const displayName = alias || masked || key.token;
    const showMasked = Boolean(alias && masked && alias !== masked);
    const teamName = key.team_id ? (teamAliasById.get(key.team_id) ?? null) : null;

    return {
      id: key.token || `${displayName}-${index}`,
      displayName,
      maskedKey: showMasked ? masked : null,
      teamName,
      spend: typeof key.spend === "number" && Number.isFinite(key.spend) ? key.spend : 0,
      maxBudget: typeof key.max_budget === "number" && Number.isFinite(key.max_budget) ? key.max_budget : null,
    };
  });
}

export function summarizeWorkspaceTeams(
  teams: readonly Team[] | undefined,
  userId: string | null | undefined,
): WorkspaceTeamItem[] {
  const uid = userId ?? "";
  return (teams ?? []).map((team) => {
    const models = (team.models ?? []).filter((m) => Boolean(m?.trim()));
    const hasAllProxyModels = models.some((m) => WILDCARD_MODELS.has(m.trim()));
    const explicitCount = models.filter((m) => !WILDCARD_MODELS.has(m.trim())).length;

    return {
      teamId: team.team_id,
      teamName: team.team_alias?.trim() || team.team_id,
      isTeamAdmin: Boolean(uid) && isUserTeamAdminForSingleTeam(team.members_with_roles ?? null, uid),
      hasAllProxyModels,
      modelCount: explicitCount,
      spend: typeof team.spend === "number" && Number.isFinite(team.spend) ? team.spend : 0,
      maxBudget: typeof team.max_budget === "number" && Number.isFinite(team.max_budget) ? team.max_budget : null,
    };
  });
}
