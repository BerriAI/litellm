import { fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { Toaster } from "@/components/ui/sonner";
import { jsonResponse, renderWithProviders, testQueryClient } from "../../../tests/test-utils";
import { MemberAIToolBudgets } from "./MemberAIToolBudgets";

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
    return Promise.resolve(jsonResponse([{ tool_id: "claude-code", spend: 0, max_budget: writes > 1 ? 0.05 : null }]));
  });
  renderWithProviders(
    <>
      <Toaster />
      <MemberAIToolBudgets teamId="demo" userId="alice" memberName="Alice" onClose={vi.fn()} />
    </>,
  );

  const limit = await screen.findByRole("spinbutton", { name: "Claude Code limit (USD)" });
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

it("loads spend and saves a limit under the selected team member and tool", async () => {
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
  renderWithProviders(<MemberAIToolBudgets teamId="demo" userId="alice" memberName="Alice" onClose={vi.fn()} />);

  const limit = await screen.findByRole("spinbutton", { name: "Claude Code limit (USD)" });
  expect(await screen.findByText("$0.02000000")).toBeInTheDocument();
  expect(screen.getByRole("spinbutton", { name: "custom-client limit (USD)" })).toBeInTheDocument();
  fireEvent.change(limit, { target: { value: "0.05" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  await waitFor(() =>
    expect(writes).toEqual([
      { path: "/team/demo/member/alice/ai_tool_budgets", body: { tool_id: "claude-code", max_budget: 0.05 } },
    ]),
  );
});
