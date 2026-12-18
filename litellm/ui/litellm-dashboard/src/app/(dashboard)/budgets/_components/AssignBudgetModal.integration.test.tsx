import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { budgetItem } from "@/app/(dashboard)/hooks/budgets/useBudgets";
import { renderWithProviders } from "../../../../../tests/test-utils";
import AssignBudgetModal from "./AssignBudgetModal";

const SAMPLE_BUDGET: budgetItem = {
  budget_id: "cap-1",
  max_budget: 25,
  soft_budget: null,
  max_parallel_requests: null,
  tpm_limit: null,
  rpm_limit: null,
  tpd_limit: null,
  model_max_budget: null,
  budget_duration: "30d",
  budget_reset_at: null,
  budget_limits: null,
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
};

const mockPost = vi.fn();

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({
    accessToken: "test-token",
    userId: "admin-1",
    userRole: "Admin",
  }),
}));

vi.mock("@/app/(dashboard)/hooks/budgets/useBudgetOptions", () => ({
  useBudgetOptions: () => ({
    data: [
      { budget_id: "cap-1", max_budget: 25, budget_duration: "30d", budget_limits: null },
      {
        budget_id: "window-cap",
        max_budget: null,
        budget_duration: null,
        budget_limits: [{ budget_duration: "1d", max_budget: 10 }],
      },
    ],
  }),
}));

vi.mock("@/app/(dashboard)/hooks/teams/useTeams", () => ({
  useTeams: () => ({
    data: [{ team_id: "team-alpha", team_alias: "Alpha Team" }],
  }),
}));

vi.mock("@/components/common_components/CustomerMultiSelect", () => ({
  default: ({ value, onChange }: { value: readonly string[]; onChange: (next: string[]) => void }) => (
    <button type="button" onClick={() => onChange([...value, "cust-1", "cust-2"])}>
      Pick test customers ({value.length})
    </button>
  ),
}));

vi.mock("@/components/networking", () => ({
  apiClient: {
    post: (...args: unknown[]) => mockPost(...args),
  },
  budgetCreateCall: vi.fn(),
  budgetUpdateCall: vi.fn(),
  budgetDeleteCall: vi.fn(),
}));

describe("AssignBudgetModal", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockPost.mockResolvedValue({
      budget_id: "cap-1",
      assigned_end_user_ids: ["cust-1", "cust-2", "cust-3"],
      assigned_user_agents: [
        {
          user_agent: "claude-code",
          tool_id: "claude-code",
          team_id: "team-alpha",
          user_id: null,
          tag_name: "LITELLM_AI_TOOL:claude-code:team:team-alpha",
        },
      ],
    });
  });

  it("submits selected end-users, manual end-user IDs, and team-scoped user-agent to /budget/assign", async () => {
    const user = userEvent.setup();
    const setIsModalVisible = vi.fn();

    renderWithProviders(
      <AssignBudgetModal
        isModalVisible
        setIsModalVisible={setIsModalVisible}
        accessToken="test-token"
        initialBudget={SAMPLE_BUDGET}
      />,
    );

    await user.click(screen.getByRole("button", { name: /Pick test customers/ }));
    fireEvent.change(screen.getByLabelText("Add new end-user IDs"), {
      target: { value: "cust-3" },
    });
    fireEvent.change(screen.getByLabelText("User-Agent"), {
      target: { value: "claude-code" },
    });

    await user.click(screen.getByLabelText("Team"));
    await user.click(await screen.findByText("Alpha Team"));

    await user.click(screen.getByRole("button", { name: "Assign Budget" }));

    await waitFor(() => {
      expect(mockPost).toHaveBeenCalledWith("/budget/assign", {
        accessToken: "test-token",
        body: {
          budget_id: "cap-1",
          end_user_ids: ["cust-1", "cust-2", "cust-3"],
          user_agent_assignments: [{ user_agent: "claude-code", team_id: "team-alpha" }],
        },
      });
    });
    expect(setIsModalVisible).toHaveBeenCalledWith(false);
  });

  it("blocks submission when a user-agent is entered without a team", async () => {
    const user = userEvent.setup();

    renderWithProviders(
      <AssignBudgetModal
        isModalVisible
        setIsModalVisible={vi.fn()}
        accessToken="test-token"
        initialBudget={SAMPLE_BUDGET}
      />,
    );

    fireEvent.change(screen.getByLabelText("User-Agent"), {
      target: { value: "claude-code" },
    });
    await user.click(screen.getByRole("button", { name: "Assign Budget" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Select a team for every User-Agent assignment.");
    expect(mockPost).not.toHaveBeenCalled();
  });

  it("excludes window budgets from the budget dropdown", async () => {
    const user = userEvent.setup();

    renderWithProviders(
      <AssignBudgetModal isModalVisible setIsModalVisible={vi.fn()} accessToken="test-token" />,
    );

    await user.click(screen.getByLabelText("Budget"));
    expect(await screen.findByText("cap-1")).toBeInTheDocument();
    expect(screen.queryByText("window-cap")).not.toBeInTheDocument();
  });
});
