/**
 * Integration tests for the Tools section
 */

import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi } from "vitest";
import { ToolsSection } from "./ToolsSection";
import { LogEntry } from "../../../types";

const logWithTools = (toolNames: string[], calledName?: string): LogEntry => ({
  request_id: "render-1",
  api_key: "key",
  team_id: "team",
  model: "gpt-4",
  model_id: "gpt-4",
  call_type: "completion",
  spend: 0.01,
  total_tokens: 100,
  prompt_tokens: 50,
  completion_tokens: 50,
  startTime: "2024-01-01T00:00:00Z",
  endTime: "2024-01-01T00:00:01Z",
  cache_hit: "none",
  messages: JSON.stringify({
    model: "gpt-4",
    messages: [{ role: "user", content: "hi" }],
    tools: toolNames.map((name) => ({
      type: "function",
      function: { name, description: `${name} description`, parameters: { type: "object", properties: {} } },
    })),
  }),
  response: JSON.stringify({
    choices: [
      {
        message: calledName
          ? { tool_calls: [{ id: "call_1", type: "function", function: { name: calledName, arguments: "{}" } }] }
          : { content: "done" },
      },
    ],
  }),
});

const isShown = (text: string) => screen.queryAllByText(text).some((el) => el.closest("[hidden]") === null);

describe("ToolsSection rendering", () => {
  it("summarises how many tools were provided and called", () => {
    render(<ToolsSection log={logWithTools(["get_weather", "search_web"], "get_weather")} />);

    expect(screen.getByText("Tools")).toBeInTheDocument();
    expect(screen.getByText("2 provided, 1 called")).toBeInTheDocument();
  });

  it("previews the first two tool names", () => {
    render(<ToolsSection log={logWithTools(["alpha", "beta", "gamma"])} />);

    expect(screen.getByText(/alpha, beta/)).toBeInTheDocument();
  });

  it("shows a search without attributing it to two tool declarations", async () => {
    const log = logWithTools([]);
    log.proxy_server_request = JSON.stringify({
      tools: [{ type: "web_search" }, { type: "web_search_preview" }],
    });
    log.response = JSON.stringify({ output: [{ type: "web_search_call" }] });

    using consoleError = vi.spyOn(console, "error");
    render(<ToolsSection log={log} />);
    expect(screen.getByText("2 provided, 0 confirmed called · Web search ran")).toBeInTheDocument();

    await userEvent.click(screen.getByText("Tools"));
    expect(screen.getByText("1. Web search")).toBeVisible();
    expect(screen.getByText("2. Web search")).toBeVisible();
    expect(screen.getAllByText("call not attributed")).toHaveLength(2);
    expect(consoleError.mock.calls.map(([message]) => message)).not.toContainEqual(
      expect.stringContaining("Encountered two children with the same key"),
    );
  });

  it("renders nothing when the log has no tools", () => {
    const { container } = render(<ToolsSection log={logWithTools([])} />);

    expect(container).toBeEmptyDOMElement();
  });

  it("reveals the tool list only after the section is expanded", async () => {
    render(<ToolsSection log={logWithTools(["get_weather", "search_web"], "get_weather")} />);

    expect(isShown("called")).toBe(false);
    expect(isShown("not called")).toBe(false);

    await userEvent.click(screen.getByText("Tools"));

    await waitFor(() => expect(isShown("called")).toBe(true));
    expect(isShown("not called")).toBe(true);
  });

  it("keeps a tool's expanded detail across a close and reopen", async () => {
    render(<ToolsSection log={logWithTools(["get_weather", "search_web"], "get_weather")} />);

    await userEvent.click(screen.getByText("Tools"));
    await userEvent.click(await screen.findByText(/1\. get_weather/));
    expect(isShown("Description")).toBe(true);

    await userEvent.click(screen.getByText("Tools"));
    await userEvent.click(screen.getByText("Tools"));

    await waitFor(() => expect(isShown("Description")).toBe(true));
  });
});
