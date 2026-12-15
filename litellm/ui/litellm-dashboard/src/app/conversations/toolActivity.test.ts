import type { DynamicToolUIPart, UIMessage } from "ai";
import { describe, expect, it } from "vitest";
import { segmentParts, toolActivityView } from "./toolActivity";

function tool(id: string, server?: string): DynamicToolUIPart {
  return {
    type: "dynamic-tool",
    toolCallId: id,
    toolName: `${server ?? "plain"}__${id}`,
    state: "output-available",
    input: {},
    output: {},
    ...(server && { callProviderMetadata: { litellm: { mcpServerId: server } } }),
  };
}

describe("segmentParts", () => {
  it("keeps tool calls from consecutive steps in one group and splits groups on text", () => {
    const parts: UIMessage["parts"] = [
      { type: "step-start" },
      tool("a", "crm"),
      { type: "step-start" },
      tool("b", "crm"),
      { type: "text", text: "Checking tickets" },
      tool("c", "desk"),
      { type: "text", text: "Done" },
    ];

    expect(segmentParts(parts)).toEqual([
      { kind: "tools", tools: [tool("a", "crm"), tool("b", "crm")], key: 1 },
      { kind: "text", text: "Checking tickets", key: 4 },
      { kind: "tools", tools: [tool("c", "desk")], key: 5 },
      { kind: "text", text: "Done", key: 6 },
    ]);
  });
});

describe("toolActivityView", () => {
  const calls = [tool("a", "crm"), tool("b", "desk"), tool("c", "crm"), tool("d")];

  it("shows only the latest call while the turn is still running", () => {
    expect(toolActivityView(calls, true)).toEqual({ kind: "single", tool: tool("d") });
  });

  it("shows a lone finished call as itself", () => {
    expect(toolActivityView([tool("a", "crm")], false)).toEqual({ kind: "single", tool: tool("a", "crm") });
  });

  it("summarizes several finished calls with each server once, in first-use order", () => {
    expect(toolActivityView(calls, false)).toEqual({
      kind: "summary",
      count: 4,
      serverIds: ["crm", "desk", undefined],
    });
  });
});
