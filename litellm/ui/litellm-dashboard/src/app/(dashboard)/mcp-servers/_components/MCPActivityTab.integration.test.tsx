import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";

import { MCPActivityTab } from "./MCPActivityTab";

const call = (id: string, fields: Record<string, unknown> = {}) => ({
  request_id: id,
  started_at: "2026-12-18T10:00:00Z",
  ended_at: "2026-12-18T10:00:01Z",
  call_type: "call_mcp_tool",
  user_id: "ann",
  team_id: null,
  status: "success",
  tool: `tool_${id}`,
  server_name: "search",
  server_id: "srv",
  error_code: null,
  error_message: null,
  ...fields,
});

const fetchMock = vi.fn<(request: Request) => Promise<Response>>();
const asked = () => fetchMock.mock.calls.map(([request]) => new URL(request.url).searchParams);

describe("MCPActivityTab", () => {
  beforeEach(() => {
    testQueryClient.clear();
    fetchMock.mockReset().mockResolvedValue(Response.json({ calls: [call("one")], next_cursor: null }));
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("lists who called which tool, and why a call failed", async () => {
    const failed = call("two", { status: "failure", error_message: "upstream said no", user_id: "bob" });
    fetchMock.mockResolvedValue(Response.json({ calls: [call("one"), failed], next_cursor: null }));
    renderWithProviders(<MCPActivityTab />);

    expect(await screen.findByRole("row", { name: /ann search tool_one Success/ })).toBeInTheDocument();
    expect(screen.getByRole("row", { name: /bob search tool_two Failure upstream said no/ })).toBeInTheDocument();
  });

  it("asks for the last seven days", async () => {
    renderWithProviders(<MCPActivityTab />);
    await screen.findByText("tool_one");
    const [first] = asked();
    const days = (Date.parse(first.get("end_date")!) - Date.parse(first.get("start_date")!)) / 86_400_000;
    expect(days).toBe(7);
    expect(first.has("status")).toBe(false);
  });

  it("loads the next page over the same time range", async () => {
    fetchMock
      .mockResolvedValueOnce(Response.json({ calls: [call("one")], next_cursor: "next" }))
      .mockResolvedValueOnce(Response.json({ calls: [call("two")], next_cursor: null }));
    renderWithProviders(<MCPActivityTab />);

    await userEvent.click(await screen.findByRole("button", { name: "Load more" }));

    expect(await screen.findByText("tool_two")).toBeInTheDocument();
    expect(screen.getByText("tool_one")).toBeInTheDocument();
    const [first, second] = asked();
    expect(second.get("cursor")).toBe("next");
    expect(second.get("start_date")).toBe(first.get("start_date"));
    expect(second.get("end_date")).toBe(first.get("end_date"));
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();
  });

  it("says why the calls could not be read", async () => {
    fetchMock.mockResolvedValue(Response.json({ detail: { error: "Missing: mcp.logs.read" } }, { status: 403 }));
    renderWithProviders(<MCPActivityTab />);

    expect(await screen.findByRole("alert")).toHaveTextContent("Missing: mcp.logs.read");
  });
});
