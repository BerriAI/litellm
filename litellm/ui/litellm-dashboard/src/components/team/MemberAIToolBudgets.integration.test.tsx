import { fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { jsonResponse, renderWithProviders } from "../../../tests/test-utils";
import { MemberAIToolBudgets } from "./MemberAIToolBudgets";

afterEach(() => vi.unstubAllGlobals());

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
  expect(screen.getByText("$0.02000000")).toBeInTheDocument();
  expect(screen.getByRole("spinbutton", { name: "custom-client limit (USD)" })).toBeInTheDocument();
  fireEvent.change(limit, { target: { value: "0.05" } });
  fireEvent.click(screen.getByRole("button", { name: "Save Claude Code limit" }));

  await waitFor(() =>
    expect(writes).toEqual([
      { path: "/team/demo/member/alice/ai_tool_budgets", body: { tool_id: "claude-code", max_budget: 0.05 } },
    ]),
  );
});
