import React from "react";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

import BudgetApprovalRequestsTab from "./BudgetApprovalRequestsTab";
import * as api from "./budgetApprovalApi";

vi.mock("@/lib/toast", () => ({
  toast: {
    success: vi.fn(),
    fromError: vi.fn(),
  },
}));

const SAMPLE_KEY_REQUEST: api.BudgetIncreaseRequestItem = {
  request_id: "req-key-1",
  entity_type: "key",
  entity_id: "eks-checkout-agent-key",
  requested_budget_id: "budget-tier-200",
  requested_max_budget: 200,
  justification: "Peak holiday checkout traffic",
  current_max_budget: 100,
  current_spend: 92.5,
  status: "pending_review",
  submitted_by: "alex@example.com",
  submitted_at: "2026-12-09T18:00:00Z",
  reviewed_by: null,
  reviewed_at: null,
  denial_reason: null,
};

const SAMPLE_MEMBER_REQUEST: api.BudgetIncreaseRequestItem = {
  request_id: "req-member-1",
  entity_type: "team_member",
  entity_id: "team-1:member-1",
  requested_budget_id: "budget-member-175",
  requested_max_budget: 175,
  justification: "End-of-quarter analysis",
  current_max_budget: 100,
  current_spend: 90,
  status: "pending_review",
  submitted_by: "member-1",
  submitted_at: "2026-12-09T18:30:00Z",
  reviewed_by: null,
  reviewed_at: null,
  denial_reason: null,
};

describe("BudgetApprovalRequestsTab", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders OSS quota banner and multi-entity approval queue", async () => {
    vi.spyOn(api, "fetchBudgetIncreaseRequests").mockResolvedValue({
      data: [SAMPLE_KEY_REQUEST, SAMPLE_MEMBER_REQUEST],
      total_count: 2,
      current_page: 1,
      total_pages: 1,
    });
    vi.spyOn(api, "fetchBudgetIncreaseQuota").mockResolvedValue({
      is_enterprise: false,
      enterprise_required_for_unlimited: true,
      used_all_time: 7,
      limit_all_time: 10,
      remaining: 3,
      upgrade_message: "Upgrade to Enterprise for unlimited budget approval requests.",
    });

    render(<BudgetApprovalRequestsTab accessToken="test-token" canModify />);

    expect(await screen.findByText(/OSS Quota: 7 \/ 10/i)).toBeInTheDocument();
    expect(screen.getByText(/Upgrade to Enterprise for unlimited budget approval requests/i)).toBeInTheDocument();
    expect(screen.getByText("eks-checkout-agent-key")).toBeInTheDocument();
    expect(screen.getByText("team-1:member-1")).toBeInTheDocument();
  });

  it("renders Enterprise unlimited banner when enterprise license is active", async () => {
    vi.spyOn(api, "fetchBudgetIncreaseRequests").mockResolvedValue({
      data: [SAMPLE_KEY_REQUEST],
      total_count: 1,
      current_page: 1,
      total_pages: 1,
    });
    vi.spyOn(api, "fetchBudgetIncreaseQuota").mockResolvedValue({
      is_enterprise: true,
      enterprise_required_for_unlimited: true,
      used_all_time: null,
      limit_all_time: null,
      remaining: null,
      upgrade_message: null,
    });

    render(<BudgetApprovalRequestsTab accessToken="test-token" canModify />);

    expect(await screen.findByText(/Enterprise: Unlimited budget approval requests/i)).toBeInTheDocument();
  });

  it("loads Lens demo preview and on-demand usage chart and submits custom approval cap", async () => {
    vi.spyOn(api, "fetchBudgetIncreaseRequests").mockResolvedValue({
      data: [SAMPLE_KEY_REQUEST],
      total_count: 1,
      current_page: 1,
      total_pages: 1,
    });
    vi.spyOn(api, "fetchBudgetIncreaseQuota").mockResolvedValue({
      is_enterprise: true,
      enterprise_required_for_unlimited: true,
      used_all_time: null,
      limit_all_time: null,
      remaining: null,
      upgrade_message: null,
    });
    vi.spyOn(api, "fetchBudgetIncreaseInsights").mockResolvedValue({
      lens_connected: false,
      insights: null,
    });
    vi.spyOn(api, "fetchBudgetIncreaseChartBlobUrl").mockResolvedValue("blob:http://localhost/chart-1");
    const approveSpy = vi.spyOn(api, "approveBudgetIncreaseRequest").mockResolvedValue({
      ...SAMPLE_KEY_REQUEST,
      status: "approved",
      reviewed_by: "admin",
    });

    render(<BudgetApprovalRequestsTab accessToken="test-token" canModify />);

    const reviewBtn = await screen.findByRole("button", { name: "Review" });
    fireEvent.click(reviewBtn);

    expect(await screen.findByText("Lens Demo Preview")).toBeInTheDocument();
    expect(await screen.findByAltText("Usage chart for eks-checkout-agent-key")).toHaveAttribute(
      "src",
      "blob:http://localhost/chart-1",
    );

    const capInput = screen.getByLabelText("Approved max budget (USD)");
    fireEvent.change(capInput, { target: { value: "250" } });
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));

    expect(approveSpy).toHaveBeenCalledWith("test-token", "req-key-1", 250);
  });

  it("shows live Lens badge when connected and submits deny reason", async () => {
    vi.spyOn(api, "fetchBudgetIncreaseRequests").mockResolvedValue({
      data: [SAMPLE_KEY_REQUEST],
      total_count: 1,
      current_page: 1,
      total_pages: 1,
    });
    vi.spyOn(api, "fetchBudgetIncreaseQuota").mockResolvedValue({
      is_enterprise: true,
      enterprise_required_for_unlimited: true,
      used_all_time: null,
      limit_all_time: null,
      remaining: null,
      upgrade_message: null,
    });
    vi.spyOn(api, "fetchBudgetIncreaseInsights").mockResolvedValue({
      lens_connected: true,
      insights: {
        ai_utilization_score: 88,
        recommendation: "approve",
        recommendation_reason: "High efficiency across production runs.",
        sessions: 312,
        avoidable_waste_pct: 9,
        cache_hit_pct: 61,
      },
    });
    vi.spyOn(api, "fetchBudgetIncreaseChartBlobUrl").mockResolvedValue(null);
    const denySpy = vi.spyOn(api, "denyBudgetIncreaseRequest").mockResolvedValue({
      ...SAMPLE_KEY_REQUEST,
      status: "denied",
      denial_reason: "Use caching first",
    });

    render(<BudgetApprovalRequestsTab accessToken="test-token" canModify />);

    fireEvent.click(await screen.findByRole("button", { name: "Review" }));

    expect(await screen.findByText("Live Lens")).toBeInTheDocument();
    expect(screen.getByText("88/100")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Denial reason (optional)"), {
      target: { value: "Use caching first" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Deny" }));

    expect(denySpy).toHaveBeenCalledWith("test-token", "req-key-1", "Use caching first");
  });

  it("renders team_member request drawer with approve and deny actions", async () => {
    vi.spyOn(api, "fetchBudgetIncreaseRequests").mockResolvedValue({
      data: [SAMPLE_MEMBER_REQUEST],
      total_count: 1,
      current_page: 1,
      total_pages: 1,
    });
    vi.spyOn(api, "fetchBudgetIncreaseQuota").mockResolvedValue({
      is_enterprise: true,
      enterprise_required_for_unlimited: true,
      used_all_time: null,
      limit_all_time: null,
      remaining: null,
      upgrade_message: null,
    });
    vi.spyOn(api, "fetchBudgetIncreaseInsights").mockResolvedValue({
      lens_connected: false,
      insights: null,
    });
    vi.spyOn(api, "fetchBudgetIncreaseChartBlobUrl").mockResolvedValue(null);

    render(<BudgetApprovalRequestsTab accessToken="test-token" canModify />);

    fireEvent.click(await screen.findByRole("button", { name: "Review" }));

    expect(await screen.findByLabelText("Approved max budget (USD)")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Approve" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Deny" })).toBeInTheDocument();
  });

  it("filters between Pending, Done, and All backlog views and entity type pills", async () => {
    const approvedTeamRequest: api.BudgetIncreaseRequestItem = {
      ...SAMPLE_KEY_REQUEST,
      request_id: "req-team-done",
      entity_type: "team",
      entity_id: "team-platform",
      status: "approved",
      reviewed_by: "admin",
    };
    const fetchSpy = vi.spyOn(api, "fetchBudgetIncreaseRequests").mockResolvedValue({
      data: [SAMPLE_KEY_REQUEST, approvedTeamRequest],
      total_count: 2,
      current_page: 1,
      total_pages: 1,
    });
    vi.spyOn(api, "fetchBudgetIncreaseQuota").mockResolvedValue({
      is_enterprise: true,
      enterprise_required_for_unlimited: true,
      used_all_time: null,
      limit_all_time: null,
      remaining: null,
      upgrade_message: null,
    });

    render(<BudgetApprovalRequestsTab accessToken="test-token" canModify />);

    expect(await screen.findByText("eks-checkout-agent-key")).toBeInTheDocument();
    expect(screen.queryByText("team-platform")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Done/i }));
    expect(await screen.findByText("team-platform")).toBeInTheDocument();
    expect(screen.queryByText("eks-checkout-agent-key")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Team" }));
    expect(fetchSpy).toHaveBeenLastCalledWith("test-token", { status: "all", entity_type: "team" });
  });
});
