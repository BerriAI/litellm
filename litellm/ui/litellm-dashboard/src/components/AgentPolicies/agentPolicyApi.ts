import { apiClient } from "@/components/networking";

export type AgentPolicyScopeType = "global" | "org" | "team" | "user";
export type AgentPolicyHarness = "claude_code" | "codex";

export interface StoredAgentPolicy {
  policy_id: string;
  scope_type: AgentPolicyScopeType;
  scope_id: string;
  config: Record<string, unknown>;
  locked_keys: string[];
  created_at?: string | null;
  created_by?: string | null;
  updated_at?: string | null;
  updated_by?: string | null;
}

export interface KeyProvenance {
  set_by: string;
  locked_by?: string | null;
}

export interface EffectiveAgentPolicyResponse {
  layers_applied: string[];
  effective_config: Record<string, unknown>;
  provenance: Record<string, KeyProvenance>;
  locked_keys: string[];
  harness_output?: Record<string, unknown> | null;
}

export interface AgentPolicyUpsertPayload {
  scope_type: AgentPolicyScopeType;
  scope_id: string;
  config: Record<string, unknown>;
  locked_keys: string[];
}

export type FleetSyncStatus = "on_latest" | "stale" | "never_fetched";

export interface FleetItemStatus {
  key_hash: string;
  key_alias?: string | null;
  user_id?: string | null;
  team_id?: string | null;
  org_id?: string | null;
  fetched_checksum?: string | null;
  expected_checksum?: string | null;
  layers_applied: string[];
  last_status_code?: number | null;
  last_fetched_at?: string | null;
  status: FleetSyncStatus;
}

export interface FleetStatusResponse {
  scope_type: AgentPolicyScopeType;
  scope_id: string;
  harness: string;
  current_checksum?: string | null;
  targeted: number;
  on_latest: number;
  stale: number;
  never_fetched: number;
  items: FleetItemStatus[];
}

export async function listAgentPolicies(
  accessToken: string,
  scopeType?: AgentPolicyScopeType,
): Promise<StoredAgentPolicy[]> {
  const data = await apiClient.get<{ policies: StoredAgentPolicy[] }>("/agent_policies", {
    accessToken,
    query: scopeType ? { scope_type: scopeType } : undefined,
  });
  return data.policies ?? [];
}

export async function upsertAgentPolicy(
  accessToken: string,
  payload: AgentPolicyUpsertPayload,
): Promise<StoredAgentPolicy> {
  return apiClient.put<StoredAgentPolicy>("/agent_policies", {
    accessToken,
    body: payload,
  });
}

export async function deleteAgentPolicy(
  accessToken: string,
  scopeType: AgentPolicyScopeType,
  scopeId: string,
): Promise<{ deleted: boolean; scope_type: AgentPolicyScopeType; scope_id: string }> {
  return apiClient.delete<{ deleted: boolean; scope_type: AgentPolicyScopeType; scope_id: string }>("/agent_policies", {
    accessToken,
    query: { scope_type: scopeType, scope_id: scopeId },
  });
}

export async function fetchEffectiveAgentPolicy(
  accessToken: string,
  params: {
    org_id?: string | null;
    team_id?: string | null;
    user_id?: string | null;
    harness?: "claude_code" | null;
  },
): Promise<EffectiveAgentPolicyResponse> {
  return apiClient.get<EffectiveAgentPolicyResponse>("/agent_policies/effective", {
    accessToken,
    query: {
      org_id: params.org_id ?? undefined,
      team_id: params.team_id ?? undefined,
      user_id: params.user_id ?? undefined,
      harness: params.harness ?? undefined,
    },
  });
}

export async function fetchAgentPolicyFleetStatus(
  accessToken: string,
  params: {
    scope_type: AgentPolicyScopeType;
    scope_id?: string;
    harness?: "claude_code";
    limit?: number;
  },
): Promise<FleetStatusResponse> {
  return apiClient.get<FleetStatusResponse>("/agent_policies/fleet", {
    accessToken,
    query: {
      scope_type: params.scope_type,
      scope_id: params.scope_id ?? "",
      harness: params.harness ?? "claude_code",
      limit: params.limit ?? 200,
    },
  });
}
