import { fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import type { components } from "@/lib/http/schema";
import { jsonResponse, renderWithProviders, testQueryClient } from "../../../tests/test-utils";
import { AIToolBudgetCell, AIToolBudgets } from "./AIToolBudgets";

type Scope = components["schemas"]["ScopeView"];
type Write = { path: string; body: unknown };

const scope = (id: string, ai_tool: string[], fields: Partial<Scope> = {}, user_id?: string[]): Scope => ({
  scope_id: id,
  budget_id: `budget-${id}`,
  match: { team_id: ["demo"], ai_tool, user_id },
  group_by: [],
  max_budget: 1,
  budget_duration: "30d",
  spend: 0,
  by_user: {},
  resets_at: "2026-12-07T00:00:00Z",
  ...fields,
});

/** Serves `/budget/scope/list` from `scopes` and records every write; `afterWrite` is what the list returns next. */
const stubScopes = (scopes: Scope[], afterWrite: Scope[] = scopes) => {
  const writes: Write[] = [];
  vi.stubGlobal("fetch", async (request: Request) => {
    if (request.method === "GET") return jsonResponse(writes.length ? afterWrite : scopes);
    writes.push({ path: new URL(request.url).pathname, body: await request.json() });
    return jsonResponse({});
  });
  return writes;
};

afterEach(() => {
  vi.unstubAllGlobals();
  testQueryClient.clear();
});

it("offers to set limits from a member row with no budget scopes", async () => {
  const onOpen = vi.fn();
  stubScopes([]);
  renderWithProviders(<AIToolBudgetCell teamId="demo" userId="alice" onOpen={onOpen} />);

  fireEvent.click(await screen.findByRole("button", { name: "Set limits" }));
  expect(onOpen).toHaveBeenCalledOnce();
});

it("creates a team scope for a tool that has no limit yet", async () => {
  const writes = stubScopes([], [scope("team", ["claude-code"], { max_budget: 0.05, spend: 0.02 })]);
  renderWithProviders(<AIToolBudgets teamId="demo" />);

  fireEvent.click(await screen.findByRole("button", { name: "Add limit" }));
  fireEvent.click(screen.getByRole("button", { name: "Set Claude Code limit" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Claude Code limit (USD)" }), { target: { value: "0.05" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  expect(await screen.findByText("$0.02 of $0.05")).toBeInTheDocument();
  expect(writes).toEqual([
    {
      path: "/budget/scope/new",
      body: {
        match: { team_id: ["demo"], ai_tool: ["claude-code"] },
        group_by: [],
        max_budget: 0.05,
        budget_duration: "30d",
      },
    },
  ]);
});

it("saves the per-member default as a scope grouped by user with the chosen reset period", async () => {
  const writes = stubScopes([], [scope("default", ["claude-code"], { group_by: ["user_id"], max_budget: 5 })]);
  renderWithProviders(<AIToolBudgets teamId="demo" />);

  fireEvent.click(await screen.findByRole("button", { name: "Add limit" }));
  fireEvent.click(screen.getByRole("button", { name: "Set Claude Code limit" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Default per member (USD)" }), { target: { value: "5" } });
  fireEvent.change(screen.getByRole("combobox", { name: "Reset period" }), { target: { value: "7d" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  expect(await screen.findByText("$5.00 default per member")).toBeInTheDocument();
  expect(screen.getByText(/^Resets /)).toBeInTheDocument();
  expect(writes).toEqual([
    {
      path: "/budget/scope/new",
      body: {
        match: { team_id: ["demo"], ai_tool: ["claude-code"] },
        group_by: ["user_id"],
        max_budget: 5,
        budget_duration: "7d",
      },
    },
  ]);
});

it("shows a member their spend against the team default, then saves an override for that member only", async () => {
  const perMember: Partial<Scope> = {
    group_by: ["user_id"],
    max_budget: 0.135,
    spend: 0.4,
    by_user: { alice: 0.150023, bob: 0.25 },
  };
  const teamDefault = scope("default", ["claude-code"], perMember);
  const writes = stubScopes(
    [teamDefault],
    [teamDefault, scope("override", ["claude-code"], { max_budget: 0.2, spend: 0.150023 }, ["alice"])],
  );
  renderWithProviders(
    <>
      <AIToolBudgetCell teamId="demo" userId="alice" onOpen={vi.fn()} />
      <AIToolBudgets teamId="demo" userId="alice" />
    </>,
  );

  expect(await screen.findByTitle("Claude Code: $0.15 · At limit")).toBeInTheDocument();
  expect(screen.getByText("Team default")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Edit Claude Code limit" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Claude Code limit (USD)" }), { target: { value: "0.2" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  expect(await screen.findByText("$0.15 of $0.20")).toBeInTheDocument();
  expect(screen.getByText("Member override")).toBeInTheDocument();
  expect(writes).toEqual([
    {
      path: "/budget/scope/new",
      body: {
        match: { team_id: ["demo"], ai_tool: ["claude-code"], user_id: ["alice"] },
        group_by: [],
        max_budget: 0.2,
        budget_duration: "30d",
      },
    },
  ]);
});

it("updates an existing team scope in place and deletes it when the limit is cleared", async () => {
  const writes = stubScopes([scope("team", ["cursor"], { max_budget: 2, spend: 1 })]);
  renderWithProviders(<AIToolBudgets teamId="demo" />);

  fireEvent.click(await screen.findByRole("button", { name: "Edit Cursor limit" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Cursor limit (USD)" }), { target: { value: "3" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Cursor limit" }));
  await waitFor(() =>
    expect(writes).toEqual([
      { path: "/budget/scope/update", body: { scope_id: "team", max_budget: 3, budget_duration: "30d" } },
    ]),
  );

  fireEvent.click(await screen.findByRole("button", { name: "Edit Cursor limit" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Cursor limit (USD)" }), { target: { value: "" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Cursor limit" }));
  await waitFor(() => expect(writes[1]).toEqual({ path: "/budget/scope/delete", body: { scope_ids: ["team"] } }));
});

it("lists a limit shared by several tools and removes it", async () => {
  const writes = stubScopes([scope("pool", ["claude-code", "codex"], { max_budget: 0.04, spend: 0.04 })], []);
  renderWithProviders(<AIToolBudgets teamId="demo" />);

  expect(await screen.findByText("Claude Code + Codex")).toBeInTheDocument();
  expect(screen.getByText("$0.04 of $0.04")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Remove Claude Code + Codex shared limit" }));

  await waitFor(() => expect(writes).toEqual([{ path: "/budget/scope/delete", body: { scope_ids: ["pool"] } }]));
  await waitFor(() => expect(screen.queryByText("Claude Code + Codex")).not.toBeInTheDocument());
});
