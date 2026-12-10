import { apiClient } from "@/components/networking";

export type BudgetEntityType = "user" | "team" | "team_member" | "organization" | "key";
export type BudgetRequestStatus = "pending_review" | "approved" | "denied" | "autorouter_assigned";

export interface BudgetIncreaseRequestItem {
  request_id: string;
  entity_type: BudgetEntityType;
  entity_id: string;
  requested_max_budget: number;
  justification: string;
  current_max_budget: number | null;
  current_spend: number | null;
  status: BudgetRequestStatus;
  submitted_by: string;
  submitted_at: string;
  reviewed_by: string | null;
  reviewed_at: string | null;
  denial_reason: string | null;
  autorouter_model: string | null;
}

export interface BudgetIncreaseListResponse {
  data: BudgetIncreaseRequestItem[];
  total_count: number;
  current_page: number;
  total_pages: number;
}

export interface BudgetIncreaseQuota {
  is_enterprise: boolean;
  enterprise_required_for_unlimited: boolean;
  used_all_time: number | null;
  limit_all_time: number | null;
  remaining: number | null;
  upgrade_message: string | null;
}

export interface LensModelMixEntry {
  model: string;
  pct: number;
  spend_usd?: number;
}

export interface LensSpendInsightsPayload {
  ai_utilization_score?: number;
  recommendation?: "approve" | "assign_autorouter" | string;
  recommendation_reason?: string;
  sessions?: number;
  avoidable_waste_pct?: number;
  avoidable_waste_usd?: number;
  cache_hit_pct?: number;
  avg_difficulty?: number | null;
  model_mix?: LensModelMixEntry[];
}

export interface BudgetRequestInsightsResponse {
  lens_connected: boolean;
  insights: LensSpendInsightsPayload | null;
}

export const DEMO_LENS_INSIGHTS: LensSpendInsightsPayload = {
  ai_utilization_score: 79,
  recommendation: "approve",
  recommendation_reason:
    "Low avoidable waste (18%) and 42% prompt cache efficiency across 148 sessions. Budget increase shows strong ROI.",
  sessions: 148,
  avoidable_waste_pct: 18,
  avoidable_waste_usd: 16.65,
  cache_hit_pct: 42,
  avg_difficulty: 6.4,
  model_mix: [{ model: "claude-sonnet-4-5", pct: 59, spend_usd: 54.6 }],
};

export function formatBudgetUsd(amount: number | null | undefined): string {
  if (amount == null || Number.isNaN(amount)) {
    return "—";
  }
  if (amount === 0) {
    return "$0.00";
  }
  if (amount < 0.01) {
    return `$${amount.toFixed(5)}`;
  }
  return `$${amount.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function computeUtilizationPct(spend: number | null, cap: number | null): number {
  if (spend == null || cap == null || cap <= 0) {
    return 0;
  }
  return Math.min(100, Math.round((spend / cap) * 1000) / 10);
}

const BASE_PATH = "/management/v1/budget_increase_requests";

export async function fetchBudgetIncreaseRequests(
  accessToken: string,
  filters: { status?: string; entity_type?: string } = {},
): Promise<BudgetIncreaseListResponse> {
  const query: Record<string, string> = {};
  if (filters.status && filters.status !== "all") {
    query.status = filters.status;
  }
  if (filters.entity_type && filters.entity_type !== "all") {
    query.entity_type = filters.entity_type;
  }
  return apiClient.get<BudgetIncreaseListResponse>(BASE_PATH, { accessToken, query });
}

export async function fetchBudgetIncreaseQuota(accessToken: string): Promise<BudgetIncreaseQuota> {
  return apiClient.get<BudgetIncreaseQuota>(`${BASE_PATH}/quota`, { accessToken });
}

export async function fetchBudgetIncreaseInsights(
  accessToken: string,
  requestId: string,
): Promise<BudgetRequestInsightsResponse> {
  try {
    return await apiClient.get<BudgetRequestInsightsResponse>(
      `${BASE_PATH}/${encodeURIComponent(requestId)}/insights`,
      { accessToken },
    );
  } catch {
    return { lens_connected: false, insights: null };
  }
}

export async function fetchBudgetIncreaseChartBlobUrl(
  accessToken: string,
  requestId: string,
): Promise<string | null> {
  try {
    const blob = await apiClient.getBlob(`${BASE_PATH}/${encodeURIComponent(requestId)}/chart.png`, { accessToken });
    return URL.createObjectURL(blob);
  } catch {
    return null;
  }
}

export async function approveBudgetIncreaseRequest(
  accessToken: string,
  requestId: string,
  newMaxBudget?: number,
): Promise<BudgetIncreaseRequestItem> {
  return apiClient.post<BudgetIncreaseRequestItem>(`${BASE_PATH}/${encodeURIComponent(requestId)}/approve`, {
    accessToken,
    body: newMaxBudget != null ? { new_max_budget: newMaxBudget } : {},
  });
}

export async function denyBudgetIncreaseRequest(
  accessToken: string,
  requestId: string,
  reason?: string,
): Promise<BudgetIncreaseRequestItem> {
  return apiClient.post<BudgetIncreaseRequestItem>(`${BASE_PATH}/${encodeURIComponent(requestId)}/deny`, {
    accessToken,
    body: reason?.trim() ? { reason: reason.trim() } : {},
  });
}

export async function assignAutorouterBudgetRequest(
  accessToken: string,
  requestId: string,
  autorouterModel: string,
): Promise<BudgetIncreaseRequestItem> {
  return apiClient.post<BudgetIncreaseRequestItem>(
    `${BASE_PATH}/${encodeURIComponent(requestId)}/assign_autorouter`,
    {
      accessToken,
      body: { autorouter_model: autorouterModel.trim() },
    },
  );
}
