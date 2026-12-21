import { fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { jsonResponse, renderWithProviders, testQueryClient } from "../../../tests/test-utils";
import { AIToolBudgetCell, AIToolBudgets } from "./AIToolBudgets";
import type { TagBudgetRow } from "./aiToolBudgetTags";

type Write = { path: string; body: unknown };

const tag = (name: string, spend: number, max_budget: number | null, budget_duration = "30d"): TagBudgetRow => ({
  name,
  models: [],
  spend,
  litellm_budget_table: { max_budget, budget_duration, budget_reset_at: "2026-12-07T00:00:00Z" },
});

const stubTags = (tags: TagBudgetRow[], afterWrite: TagBudgetRow[] = tags) => {
  const writes: Write[] = [];
  vi.stubGlobal("fetch", async (request: Request) => {
    if (request.method === "GET") return jsonResponse(writes.length ? afterWrite : tags);
    writes.push({ path: new URL(request.url).pathname, body: await request.json() });
    return jsonResponse({});
  });
  return writes;
};

afterEach(() => {
  vi.unstubAllGlobals();
  testQueryClient.clear();
});

it("offers to set limits from a member row with no AI tool tags", async () => {
  const onOpen = vi.fn();
  stubTags([]);
  renderWithProviders(<AIToolBudgetCell teamId="demo" userId="alice" onOpen={onOpen} />);

  fireEvent.click(await screen.findByRole("button", { name: "Set limits" }));
  expect(onOpen).toHaveBeenCalledOnce();
});

it("creates the team's tag budget for a tool that has no limit yet", async () => {
  const writes = stubTags([], [tag("LITELLM_AI_TOOL:claude-code:team:demo", 0.02, 0.05, "7d")]);
  renderWithProviders(<AIToolBudgets teamId="demo" />);

  fireEvent.click(await screen.findByRole("button", { name: "Add limit" }));
  fireEvent.click(screen.getByRole("button", { name: "Set Claude Code limit" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Claude Code limit (USD)" }), { target: { value: "0.05" } });
  fireEvent.change(screen.getByRole("combobox", { name: "Reset period" }), { target: { value: "7d" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  expect(await screen.findByText("$0.02 of $0.05")).toBeInTheDocument();
  expect(screen.getByText(/^Resets /)).toBeInTheDocument();
  expect(writes).toEqual([
    {
      path: "/tag/new",
      body: {
        name: "LITELLM_AI_TOOL:claude-code:team:demo",
        description: "AI tool budget for claude-code, team demo",
        max_budget: 0.05,
        budget_duration: "7d",
      },
    },
  ]);
});

it("shows a member their own spend and limit, not the team's, and saves the member's tag budget", async () => {
  const teamTag = tag("LITELLM_AI_TOOL:claude-code:team:demo", 0.4, 10);
  const memberTag = "LITELLM_AI_TOOL:claude-code:team:demo:user:alice";
  const writes = stubTags([teamTag, tag(memberTag, 0.150023, 0.135)], [teamTag, tag(memberTag, 0.150023, 0.2)]);
  renderWithProviders(
    <>
      <AIToolBudgetCell teamId="demo" userId="alice" onOpen={vi.fn()} />
      <AIToolBudgets teamId="demo" userId="alice" />
    </>,
  );

  expect(await screen.findByTitle("Claude Code: $0.15 · At limit")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Edit Claude Code limit" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Claude Code limit (USD)" }), { target: { value: "0.2" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  expect(await screen.findByText("$0.15 of $0.20")).toBeInTheDocument();
  expect(writes).toEqual([{ path: "/tag/update", body: { name: memberTag, max_budget: 0.2, budget_duration: "30d" } }]);
});

it("updates an existing team tag budget in place and clears its limit without deleting the tag", async () => {
  const name = "LITELLM_AI_TOOL:cursor:team:demo";
  const writes = stubTags([tag(name, 1, 2)]);
  renderWithProviders(<AIToolBudgets teamId="demo" />);

  fireEvent.click(await screen.findByRole("button", { name: "Edit Cursor limit" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Cursor limit (USD)" }), { target: { value: "3" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Cursor limit" }));
  await waitFor(() =>
    expect(writes).toEqual([{ path: "/tag/update", body: { name, max_budget: 3, budget_duration: "30d" } }]),
  );

  fireEvent.click(await screen.findByRole("button", { name: "Edit Cursor limit" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Cursor limit (USD)" }), { target: { value: "" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Cursor limit" }));
  await waitFor(() =>
    expect(writes[1]).toEqual({ path: "/tag/update", body: { name, max_budget: null, budget_duration: "30d" } }),
  );
});

it("shows a limit under one cent as the exact amount in the editor", async () => {
  stubTags([tag("LITELLM_AI_TOOL:cursor:team:demo", 0, 0.000001)]);
  renderWithProviders(<AIToolBudgets teamId="demo" />);

  fireEvent.click(await screen.findByRole("button", { name: "Edit Cursor limit" }));

  expect(screen.getByRole("textbox", { name: "Cursor limit (USD)" })).toHaveValue("0.000001");
});

it("updates the tag when creating it is refused because it already exists", async () => {
  const name = "LITELLM_AI_TOOL:claude-code:team:demo";
  const writes: Write[] = [];
  vi.stubGlobal("fetch", async (request: Request) => {
    if (request.method === "GET") return jsonResponse([]);
    const path = new URL(request.url).pathname;
    writes.push({ path, body: await request.json() });
    return path === "/tag/new" ? jsonResponse({ detail: `Tag ${name} already exists` }, 400) : jsonResponse({});
  });
  renderWithProviders(<AIToolBudgets teamId="demo" />);

  fireEvent.click(await screen.findByRole("button", { name: "Set Claude Code limit" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Claude Code limit (USD)" }), { target: { value: "5" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  await waitFor(() => expect(writes.map(({ path }) => path)).toEqual(["/tag/new", "/tag/update"]));
  expect(writes[1].body).toEqual({ name, max_budget: 5, budget_duration: "30d" });
});
