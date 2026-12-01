import { fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { Toaster } from "@/components/ui/sonner";
import { jsonResponse, renderWithProviders, testQueryClient } from "../../../tests/test-utils";
import { AIToolBudgetCell, AIToolBudgets } from "./AIToolBudgets";

vi.unmock("@/lib/toast");

afterEach(() => {
  vi.unstubAllGlobals();
  testQueryClient.clear();
});

it("offers to set limits from a member row with no recorded tools", async () => {
  const onOpen = vi.fn();
  vi.stubGlobal("fetch", () => Promise.resolve(jsonResponse([])));
  renderWithProviders(<AIToolBudgetCell teamId="demo" userId="alice" onOpen={onOpen} />);

  fireEvent.click(await screen.findByRole("button", { name: "Set limits" }));
  expect(onOpen).toHaveBeenCalledOnce();
});

it.each(["alice", undefined])("reveals the tool editor choices for scope %s with no limits", async (userId) => {
  vi.stubGlobal("fetch", () => Promise.resolve(jsonResponse([])));
  renderWithProviders(<AIToolBudgets teamId="demo" userId={userId} />);

  expect(await screen.findByText("Limit spend per AI tool, like Claude Code, Cursor or GitHub Copilot.")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Add limit" }));
  expect(screen.getByText("Tools with no spend or limit")).toHaveFocus();
  fireEvent.click(screen.getByRole("button", { name: "Set Claude Code limit" }));
  expect(screen.getByRole("textbox", { name: "Claude Code limit (USD)" })).toBeVisible();
});

it("shows a save error and lets the admin retry the same limit", async () => {
  let writes = 0;
  vi.stubGlobal("fetch", (request: Request) => {
    if (request.method === "PUT" && ++writes === 1) {
      return Promise.reject(new TypeError("Network error"));
    }
    return Promise.resolve(
      jsonResponse([{ tool_id: "claude-code", spend: 0.01, max_budget: writes > 1 ? 0.05 : null }]),
    );
  });
  renderWithProviders(
    <>
      <Toaster />
      <AIToolBudgets teamId="demo" userId="alice" />
    </>,
  );

  fireEvent.click(await screen.findByRole("button", { name: "Set Claude Code limit" }));
  const limit = screen.getByRole("textbox", { name: "Claude Code limit (USD)" });
  const save = screen.getByRole("button", { name: "Save Claude Code limit" });
  fireEvent.change(limit, { target: { value: "0.05" } });
  expect(save).toBeEnabled();
  fireEvent.click(save);
  expect(await screen.findByText("Could not save the AI tool budget. Please try again.")).toBeInTheDocument();
  expect(limit).toHaveValue("0.05");
  expect(save).toBeEnabled();
  fireEvent.click(save);
  expect(await screen.findByText("AI tool budget saved")).toBeInTheDocument();
});

it.each([
  { userId: "alice", path: "/team/demo/member/alice/ai_tool_budgets" },
  { userId: undefined, path: "/team/demo/ai_tool_budgets" },
])("loads spend and saves a limit at $path", async ({ userId, path }) => {
  const writes: Array<{ path: string; body: unknown }> = [];
  const fetchCalls = async (request: Request) => {
    if (request.method === "PUT") {
      writes.push({ path: new URL(request.url).pathname, body: await request.json() });
    }
    return jsonResponse([
      { tool_id: "claude-code", spend: 0.02, max_budget: writes.length ? 0.05 : null },
      { tool_id: "user-agent:custom-client", spend: 0.01, max_budget: null },
    ]);
  };
  vi.stubGlobal("fetch", fetchCalls);
  renderWithProviders(<AIToolBudgets teamId="demo" userId={userId} />);

  expect(await screen.findByText("$0.02 spent · No limit")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Set custom-client limit" })).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Set Claude Code limit" }));
  const limit = screen.getByRole("textbox", { name: "Claude Code limit (USD)" });
  fireEvent.change(limit, { target: { value: "0.05" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  await waitFor(() => expect(writes).toEqual([{ path, body: { tool_id: "claude-code", max_budget: 0.05 } }]));
  expect(await screen.findByText("$0.02 of $0.05")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Add limit" })).not.toBeInTheDocument();
});

it("shows at-risk tools on the member row and updates it when a limit changes", async () => {
  const open = vi.fn();
  vi.stubGlobal("fetch", (request: Request) =>
    Promise.resolve(
      jsonResponse([
        { tool_id: "claude-code", spend: 0.150023, max_budget: request.method === "PUT" ? 0.2 : 0.135 },
        { tool_id: "cursor", spend: 0.008, max_budget: 0.01 },
      ]),
    ),
  );
  renderWithProviders(
    <>
      <AIToolBudgetCell teamId="demo" userId="alice" onOpen={open} />
      <AIToolBudgets teamId="demo" userId="alice" />
    </>,
  );

  expect(await screen.findByTitle("Claude Code: $0.15 · At limit")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "View AI tool spend and limits" }));
  expect(open).toHaveBeenCalledOnce();
  expect(screen.getByTitle("Cursor: <$0.01 · Near limit")).toBeInTheDocument();
  expect(screen.getByRole("meter", { name: "Claude Code" })).toHaveAttribute("aria-valuetext", "$0.15 of $0.14");
  expect(screen.getByRole("meter", { name: "Cursor" })).toHaveAttribute("aria-valuetext", "<$0.01 of $0.01");
  const link = screen.getByRole("link", { name: "View usage for Claude Code" });
  expect(link).toHaveTextContent("View usage");
  const url = new URL(link.getAttribute("href") ?? "", "http://localhost");
  const scope = {
    view: "team",
    team: "demo",
    budget_tool: "claude-code",
    client_team: "demo",
    client_user: "alice",
  };
  expect(Object.fromEntries(url.searchParams)).toEqual(scope);
  expect(screen.getByRole("link", { name: "View usage for Cursor" })).toHaveAttribute(
    "href",
    expect.stringContaining("budget_tool=cursor"),
  );
  const allTools = screen.getByRole("link", { name: "View usage for all AI tools" });
  expect(Object.fromEntries(new URL(allTools.getAttribute("href") ?? "", url).searchParams)).toEqual({
    ...scope,
    budget_tool: "all",
  });

  fireEvent.click(screen.getByRole("button", { name: "Edit Claude Code limit" }));
  const limit = screen.getByRole("textbox", { name: "Claude Code limit (USD)" });
  expect(limit).toHaveDisplayValue("0.14");
  fireEvent.change(limit, { target: { value: "0.2" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));
  expect(await screen.findByText("$0.15 of $0.20")).toBeInTheDocument();
  expect(screen.queryByTitle("Claude Code: $0.15 · At limit")).not.toBeInTheDocument();
});

it("saves a team default and shows the shared budget reset date", async () => {
  const writes: unknown[] = [];
  vi.stubGlobal("fetch", async (request: Request) => {
    if (request.method === "PUT") writes.push(await request.json());
    if (!writes.length) return jsonResponse([]);
    return jsonResponse([
      {
        tool_id: "claude-code",
        spend: 0,
        max_budget: null,
        default_member_max_budget: 5,
        budget_duration: "7d",
        budget_reset_at: "2026-12-07T12:00:00Z",
      },
    ]);
  });
  renderWithProviders(<AIToolBudgets teamId="demo" />);

  fireEvent.click(await screen.findByRole("button", { name: "Add limit" }));
  fireEvent.click(await screen.findByRole("button", { name: "Set Claude Code limit" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Default per member (USD)" }), { target: { value: "5" } });
  fireEvent.change(screen.getByRole("combobox", { name: "Reset period" }), { target: { value: "7d" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  expect(await screen.findByText("$5.00 default per member")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Add limit" })).not.toBeInTheDocument();
  expect(screen.getByText(/^Resets /)).toBeInTheDocument();
  expect(writes).toEqual([
    { tool_id: "claude-code", max_budget: null, default_member_max_budget: 5, budget_duration: "7d" },
  ]);
});

it("preserves the exact saved limit when only the reset period changes inside a member form", async () => {
  const saved = [{ tool_id: "claude-code", spend: 0, max_budget: 0.135 }];
  const write = vi.fn<(request: Request) => Promise<void>>();
  vi.stubGlobal("fetch", async (request: Request) => {
    if (request.method === "PUT") await write(request);
    return jsonResponse(saved);
  });
  const submitMember = vi.fn();
  renderWithProviders(
    <form onSubmit={submitMember}>
      <AIToolBudgets teamId="demo" userId="alice" />
    </form>,
  );

  fireEvent.click(await screen.findByRole("button", { name: "Edit Claude Code limit" }));
  fireEvent.change(screen.getByRole("combobox", { name: "Reset period" }), { target: { value: "7d" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  await waitFor(() => expect(write).toHaveBeenCalledTimes(1));
  expect(await write.mock.calls[0][0].json()).toEqual({
    tool_id: "claude-code",
    max_budget: 0.135,
    budget_duration: "7d",
  });
  expect(submitMember).not.toHaveBeenCalled();
});
