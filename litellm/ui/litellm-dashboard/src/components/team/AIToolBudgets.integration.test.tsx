import { fireEvent, renderWithProviders, screen } from "@/../tests/test-utils";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";

import AIToolBudgets from "./AIToolBudgets";

it("creates a pooled tool budget, shows its spend and limit, and deletes it", async () => {
  const scope = {
    scope_id: "scope",
    budget_id: "budget",
    match: { team_id: ["team"], ai_tool: ["claude-code", "codex"] },
    group_by: [],
    max_budget: 10,
    budget_duration: "1mo",
    spend: 3,
    by_user: {},
    resets_at: "2026-12-01",
  };
  const network = vi
    .fn<typeof fetch>()
    .mockResolvedValueOnce(Response.json([]))
    .mockResolvedValueOnce(Response.json(scope))
    .mockResolvedValueOnce(Response.json([scope]))
    .mockResolvedValueOnce(Response.json(1))
    .mockResolvedValueOnce(Response.json([]));
  vi.stubGlobal("fetch", network);
  try {
    const user = userEvent.setup();
    renderWithProviders(<AIToolBudgets teamId="team" />);
    expect(await screen.findByText("No AI tool budgets for this team.")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("AI tool IDs (comma-separated)"), {
      target: { value: "claude-code, codex" },
    });
    fireEvent.change(screen.getByLabelText("Limit (USD)"), { target: { value: "10" } });
    await user.click(screen.getByRole("button", { name: "Create AI tool budget" }));
    expect(await screen.findByText("$3 spent / $10 limit per 1mo")).toBeInTheDocument();
    const created = network.mock.calls[1]?.[0];
    expect(created).toBeInstanceOf(Request);
    if (!(created instanceof Request)) throw new Error("Expected a create request");
    expect(new URL(created.url).pathname).toBe("/budget/scope/new");
    const expectedCreate = {
      match: scope.match,
      group_by: [],
      max_budget: 10,
      budget_duration: "1mo",
    };
    expect(await created.json()).toEqual(expectedCreate);
    await user.click(screen.getByRole("button", { name: "Delete budget scope" }));
    expect(await screen.findByText("No AI tool budgets for this team.")).toBeInTheDocument();
    const deleted = network.mock.calls[3]?.[0];
    expect(deleted).toBeInstanceOf(Request);
    if (!(deleted instanceof Request)) throw new Error("Expected a delete request");
    expect(new URL(deleted.url).pathname).toBe("/budget/scope/delete");
    expect(await deleted.json()).toEqual({ scope_ids: ["scope"] });
  } finally {
    vi.unstubAllGlobals();
  }
});
