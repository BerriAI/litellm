import { describe, expect, it } from "vitest";
import { buildAssignBudgetPayload, type AssignBudgetFormInput } from "./assignBudgetPayload";

describe("buildAssignBudgetPayload", () => {
  it("merges and deduplicates selected and manual end-user IDs with user-agent assignments", () => {
    const input: AssignBudgetFormInput = {
      budgetId: " cap-1 ",
      selectedEndUserIds: ["cust-1", "cust-2"],
      manualEndUserIds: "cust-2, cust-3 , ",
      userAgentRows: [
        { id: "1", userAgent: " claude-code ", teamId: "team-a" },
        { id: "2", userAgent: "claude-code", teamId: "team-a" },
        { id: "3", userAgent: "", teamId: null },
      ],
    };

    expect(buildAssignBudgetPayload(input)).toEqual({
      ok: true,
      payload: {
        budget_id: "cap-1",
        end_user_ids: ["cust-1", "cust-2", "cust-3"],
        user_agent_assignments: [{ user_agent: "claude-code", team_id: "team-a" }],
      },
    });
  });

  it("requires a budget ID", () => {
    const input: AssignBudgetFormInput = {
      budgetId: null,
      selectedEndUserIds: ["cust-1"],
      manualEndUserIds: "",
      userAgentRows: [],
    };
    expect(buildAssignBudgetPayload(input)).toEqual({ ok: false, error: "budgetRequired" });
  });

  it("requires at least one end-user or user-agent target", () => {
    const input: AssignBudgetFormInput = {
      budgetId: "cap-1",
      selectedEndUserIds: [],
      manualEndUserIds: " , ",
      userAgentRows: [{ id: "1", userAgent: "", teamId: null }],
    };
    expect(buildAssignBudgetPayload(input)).toEqual({ ok: false, error: "targetRequired" });
  });

  it("requires a team whenever a user-agent is specified", () => {
    const input: AssignBudgetFormInput = {
      budgetId: "cap-1",
      selectedEndUserIds: [],
      manualEndUserIds: "",
      userAgentRows: [{ id: "1", userAgent: "claude-code", teamId: null }],
    };
    expect(buildAssignBudgetPayload(input)).toEqual({ ok: false, error: "teamRequiredForUserAgent" });
  });

  it("requires a user-agent whenever a team is selected in a user-agent row", () => {
    const input: AssignBudgetFormInput = {
      budgetId: "cap-1",
      selectedEndUserIds: [],
      manualEndUserIds: "",
      userAgentRows: [{ id: "1", userAgent: "   ", teamId: "team-a" }],
    };
    expect(buildAssignBudgetPayload(input)).toEqual({ ok: false, error: "userAgentRequiredForTeam" });
  });
});
