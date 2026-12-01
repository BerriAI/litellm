import { fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { Toaster } from "@/components/ui/sonner";
import { jsonResponse, renderWithProviders, testQueryClient } from "../../../tests/test-utils";
import { AIToolBudgetAction, AIToolBudgets } from "./AIToolBudgets";

vi.unmock("@/lib/toast");

afterEach(() => {
  vi.unstubAllGlobals();
  testQueryClient.clear();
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
      <AIToolBudgets teamId="demo" userId="alice" name="Alice" onClose={vi.fn()} />
    </>,
  );

  fireEvent.click(await screen.findByRole("button", { name: "Set Claude Code limit" }));
  const limit = screen.getByRole("spinbutton", { name: "Claude Code limit (USD)" });
  const save = screen.getByRole("button", { name: "Save Claude Code limit" });
  fireEvent.change(limit, { target: { value: "0.05" } });
  expect(save).toBeEnabled();
  fireEvent.click(save);
  expect(await screen.findByText("Could not save the AI tool budget. Please try again.")).toBeInTheDocument();
  expect(limit).toHaveValue(0.05);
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
  renderWithProviders(<AIToolBudgets teamId="demo" userId={userId} name={userId ?? "Demo"} onClose={vi.fn()} />);

  expect(await screen.findByText("$0.02 spent · No limit")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Set custom-client limit" })).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Set Claude Code limit" }));
  const limit = screen.getByRole("spinbutton", { name: "Claude Code limit (USD)" });
  fireEvent.change(limit, { target: { value: "0.05" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  await waitFor(() => expect(writes).toEqual([{ path, body: { tool_id: "claude-code", max_budget: 0.05 } }]));
  expect(await screen.findByText("$0.02 of $0.05")).toBeInTheDocument();
});

it("shows at-risk tools on the member row and updates it when a limit changes", async () => {
  vi.stubGlobal("fetch", (request: Request) =>
    Promise.resolve(
      jsonResponse([
        { tool_id: "claude-code", spend: 0.15, max_budget: request.method === "PUT" ? 0.2 : 0.135 },
        { tool_id: "cursor", spend: 0.08, max_budget: 0.1 },
      ]),
    ),
  );
  renderWithProviders(
    <>
      <AIToolBudgetAction teamId="demo" userId="alice" onOpen={vi.fn()} />
      <AIToolBudgets teamId="demo" userId="alice" name="Alice" onClose={vi.fn()} />
    </>,
  );

  expect(await screen.findByText("$0.23 in tool spend", { exact: false })).toBeInTheDocument();
  expect(screen.getByText("· 1 at limit")).toBeInTheDocument();
  expect(screen.getByText("· 1 near limit")).toBeInTheDocument();
  expect(screen.getByRole("meter", { name: "Claude Code" })).toHaveAttribute("aria-valuetext", "$0.15 of $0.135");
  const link = screen.getByRole("link", { name: "View Claude Code usage for this member" });
  const url = new URL(link.getAttribute("href") ?? "", "http://localhost");
  const scope = {
    view: "team",
    team: "demo",
    client: "claude-code",
    client_team: "demo",
    client_user: "alice",
  };
  expect(Object.fromEntries(url.searchParams)).toEqual(scope);

  fireEvent.click(screen.getByRole("button", { name: "Edit Claude Code limit" }));
  fireEvent.change(screen.getByRole("spinbutton", { name: "Claude Code limit (USD)" }), { target: { value: "0.2" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));
  expect(await screen.findByText("$0.15 of $0.20")).toBeInTheDocument();
  expect(screen.queryByText("· 1 at limit")).not.toBeInTheDocument();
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
  renderWithProviders(<AIToolBudgets teamId="demo" name="Demo" onClose={vi.fn()} />);

  fireEvent.click(await screen.findByRole("button", { name: "Set Claude Code limit" }));
  fireEvent.change(screen.getByRole("spinbutton", { name: "Default per member (USD)" }), { target: { value: "5" } });
  fireEvent.change(screen.getByRole("combobox", { name: "Reset period" }), { target: { value: "7d" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  expect(await screen.findByText("$5.00 default per member")).toBeInTheDocument();
  expect(screen.getByText(/^Resets /)).toBeInTheDocument();
  expect(writes).toEqual([
    { tool_id: "claude-code", max_budget: null, default_member_max_budget: 5, budget_duration: "7d" },
  ]);
});
