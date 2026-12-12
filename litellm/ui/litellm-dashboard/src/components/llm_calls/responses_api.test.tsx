import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import openai from "openai";
import { makeOpenAIResponsesRequest } from "./responses_api";
import { MessageType } from "../chat_ui/types";
import type { TokenUsage } from "../chat_ui/ResponseMetrics";
import type { MCPEvent } from "../mcp_tools/types";

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: vi.fn(() => "https://backend.example.com"),
  getGatewayBaseUrl: vi.fn(() => "https://gateway.example.com"),
}));

const mockResponsesCreate = vi.fn();
const mockPost = vi.fn();
const mockClient = {
  responses: {
    create: mockResponsesCreate,
  },
  post: mockPost,
};

vi.mock("openai", async (importOriginal) => {
  const actual = await importOriginal<typeof import("openai")>();
  return {
    default: {
      OpenAI: vi.fn(function () {
        return mockClient;
      }),
      APIError: actual.APIError,
    },
  };
});

const nonStreamingResponse = (data: unknown, headers: Record<string, string> = {}) => ({
  withResponse: async () => ({ data, response: { headers: new Headers(headers) } }),
});

describe("responses_api", () => {
  const mockUpdateTextUI = vi.fn();
  const messages: MessageType[] = [{ role: "user", content: "Hello" }];

  beforeEach(() => {
    const mockEvents = [
      { type: "response.output_text.delta", delta: "Hi" },
      {
        type: "response.completed",
        response: {
          id: "resp_123",
          usage: { output_tokens: 2, input_tokens: 5, total_tokens: 7 },
        },
      },
    ];

    async function* mockStream() {
      for (const event of mockEvents) {
        yield event;
      }
    }

    mockResponsesCreate.mockResolvedValue(mockStream());
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  it("should send a basic responses request", async () => {
    await makeOpenAIResponsesRequest(messages, mockUpdateTextUI, "gpt-4", "test-token");

    expect(openai.OpenAI).toHaveBeenCalledWith(expect.objectContaining({ baseURL: "https://gateway.example.com" }));
    expect(mockResponsesCreate).toHaveBeenCalledTimes(1);
    expect(mockResponsesCreate).toHaveBeenCalledWith(
      expect.objectContaining({
        model: "gpt-4",
        input: [
          {
            role: "user",
            content: "Hello",
            type: "message",
          },
        ],
        stream: true,
      }),
      { signal: undefined },
    );
    expect(mockUpdateTextUI).toHaveBeenCalledWith("assistant", "Hi", "gpt-4");
  });

  it("replays completed MCP calls and results in conversation order without partial or discovery events", async () => {
    const item = {
      type: "mcp_call",
      id: "mcp-inventory",
      name: "lookup_inventory",
      arguments: '{"location":"warehouse"}',
      output: '{"quantity":17}',
    };
    const events: MCPEvent[] = [
      { type: "response.output_item.done", item: { type: "mcp_list_tools", tools: [] } },
      { type: "response.output_item.added", item },
      { type: "response.mcp_call.in_progress", item_id: item.id },
      { type: "response.output_item.done", item },
      {
        type: "response.output_item.done",
        item_id: "mcp-empty",
        item: { ...item, id: undefined, output: "" },
      },
      { type: "response.output_item.done", item: { ...item, id: undefined } },
      { type: "response.output_item.done", item: { ...item, name: undefined } },
      { type: "response.output_item.done", item: { ...item, arguments: undefined } },
      { type: "response.output_item.done", item: { ...item, output: undefined } },
    ];
    const originalEvents = structuredClone(events);
    const history = [
      { role: "user", content: "Check inventory", mcpEvents: events },
      { role: "assistant", content: "Lookup completed", mcpEvents: events },
      { role: "user", content: "What was the quantity?" },
    ];

    await makeOpenAIResponsesRequest(history, mockUpdateTextUI, "model", "test-token");

    expect(mockResponsesCreate.mock.calls[0][0].input).toEqual([
      { role: "user", content: "Check inventory", type: "message" },
      { type: "function_call", call_id: item.id, name: item.name, arguments: item.arguments },
      { type: "function_call_output", call_id: item.id, output: item.output },
      { type: "function_call", call_id: "mcp-empty", name: item.name, arguments: item.arguments },
      { type: "function_call_output", call_id: "mcp-empty", output: "" },
      { role: "assistant", content: "Lookup completed", type: "message" },
      { role: "user", content: "What was the quantity?", type: "message" },
    ]);
    expect(events).toEqual(originalEvents);
  });

  it("replays an MCP-only assistant turn without an empty message", async () => {
    const history = [
      {
        role: "assistant",
        content: "",
        mcpEvents: [
          {
            type: "response.output_item.done",
            item: { type: "mcp_call", id: "mcp-only", name: "lookup", arguments: "{}", output: "17" },
          },
        ],
      },
      { role: "user", content: "What was the quantity?" },
    ];

    await makeOpenAIResponsesRequest(history, mockUpdateTextUI, "model", "test-token");

    expect(mockResponsesCreate.mock.calls[0][0].input).toEqual([
      { type: "function_call", call_id: "mcp-only", name: "lookup", arguments: "{}" },
      { type: "function_call_output", call_id: "mcp-only", output: "17" },
      { role: "user", content: "What was the quantity?", type: "message" },
    ]);
  });

  it("should send a non-streaming request and render the whole output at once when streaming is disabled", async () => {
    mockResponsesCreate.mockReturnValueOnce(
      nonStreamingResponse({
        id: "resp_456",
        output: [
          {
            type: "message",
            content: [
              { type: "output_text", text: "Full " },
              { type: "output_text", text: "answer" },
            ],
          },
        ],
        usage: { output_tokens: 3, input_tokens: 4, total_tokens: 7 },
      }),
    );

    const onTimingData = vi.fn();
    const onUsageData = vi.fn();
    const onResponseId = vi.fn();

    await makeOpenAIResponsesRequest(
      messages,
      mockUpdateTextUI,
      "gpt-4",
      "test-token",
      undefined, // tags
      undefined, // signal
      undefined, // onReasoningContent
      onTimingData,
      onUsageData,
      undefined, // traceId
      undefined, // vector_store_ids
      undefined, // guardrails
      undefined, // policies
      undefined, // selectedMCPServers
      undefined, // previousResponseId
      onResponseId,
      undefined, // onMCPEvent
      undefined, // codeInterpreterEnabled
      undefined, // onCodeInterpreterResult
      undefined, // customBaseUrl
      undefined, // mcpServers
      undefined, // mcpServerToolRestrictions
      undefined, // mcpToolsets
      false, // streamingEnabled
    );

    expect(mockResponsesCreate).toHaveBeenCalledTimes(1);
    expect(mockResponsesCreate.mock.calls[0][0].stream).toBe(false);

    expect(mockUpdateTextUI).toHaveBeenCalledTimes(1);
    expect(mockUpdateTextUI).toHaveBeenCalledWith("assistant", "Full answer", "gpt-4");

    expect(onUsageData).toHaveBeenCalledWith({ completionTokens: 3, promptTokens: 4, totalTokens: 7 }, "");
    expect(onResponseId).toHaveBeenCalledWith("resp_456");
    expect(onTimingData).not.toHaveBeenCalled();
  });

  it.each([
    [["__all__"], [], [{ server_label: "litellm", server_url: "litellm_proxy/mcp" }]],
    [
      ["server-1"],
      [{ server_id: "server-1", server_name: "my server" }],
      [{ server_label: "my server", server_url: "litellm_proxy/mcp/my server" }],
    ],
  ])(
    "sends MCP selection %j as gateway references the proxy runs for any model",
    async (selected, servers, expected) => {
      await makeOpenAIResponsesRequest(
        messages,
        mockUpdateTextUI,
        "gemini-pro",
        "test-token",
        undefined, // tags
        undefined, // signal
        undefined, // onReasoningContent
        undefined, // onTimingData
        undefined, // onUsageData
        undefined, // traceId
        undefined, // vector_store_ids
        undefined, // guardrails
        undefined, // policies
        selected,
        undefined, // previousResponseId
        undefined, // onResponseId
        undefined, // onMCPEvent
        undefined, // codeInterpreterEnabled
        undefined, // onCodeInterpreterResult
        undefined, // customBaseUrl
        servers as never,
      );

      expect(mockResponsesCreate.mock.calls[0][0].tools).toEqual(
        expected.map((tool) => ({ type: "mcp", require_approval: "never", ...tool })),
      );
    },
  );

  it("should report total latency in both streaming and non-streaming modes", async () => {
    const onTotalLatency = vi.fn();
    const callWithStreaming = (streamingEnabled: boolean) =>
      makeOpenAIResponsesRequest(
        messages,
        mockUpdateTextUI,
        "gpt-4",
        "test-token",
        undefined, // tags
        undefined, // signal
        undefined, // onReasoningContent
        undefined, // onTimingData
        undefined, // onUsageData
        undefined, // traceId
        undefined, // vector_store_ids
        undefined, // guardrails
        undefined, // policies
        undefined, // selectedMCPServers
        undefined, // previousResponseId
        undefined, // onResponseId
        undefined, // onMCPEvent
        undefined, // codeInterpreterEnabled
        undefined, // onCodeInterpreterResult
        undefined, // customBaseUrl
        undefined, // mcpServers
        undefined, // mcpServerToolRestrictions
        undefined, // mcpToolsets
        streamingEnabled,
        onTotalLatency,
      );

    await callWithStreaming(true);
    expect(onTotalLatency).toHaveBeenCalledTimes(1);
    expect(onTotalLatency).toHaveBeenLastCalledWith(expect.any(Number));

    mockResponsesCreate.mockReturnValueOnce(
      nonStreamingResponse({
        id: "resp_latency",
        output: [{ type: "message", content: [{ type: "output_text", text: "Answer" }] }],
      }),
    );

    await callWithStreaming(false);
    expect(onTotalLatency).toHaveBeenCalledTimes(2);
    expect(onTotalLatency).toHaveBeenLastCalledWith(expect.any(Number));
  });

  it("should forward the cost the proxy reports on the streamed usage object", async () => {
    async function* streamWithCost() {
      yield { type: "response.output_text.delta", delta: "Hi" };
      yield {
        type: "response.completed",
        response: {
          id: "resp_cost",
          usage: { output_tokens: 12, input_tokens: 12, total_tokens: 24, cost: 0.000063 },
        },
      };
    }
    mockResponsesCreate.mockResolvedValueOnce(streamWithCost());

    const onUsageData = vi.fn();

    await makeOpenAIResponsesRequest(
      messages,
      mockUpdateTextUI,
      "gpt-4",
      "test-token",
      undefined,
      undefined,
      undefined,
      undefined,
      onUsageData,
    );

    expect(onUsageData).toHaveBeenCalledWith(
      { completionTokens: 12, promptTokens: 12, totalTokens: 24, cost: 0.000063 },
      "",
    );
  });

  it("should report the response id and usage when the stream ends with response.incomplete", async () => {
    async function* streamCutOffAtTheTokenLimit() {
      yield { type: "response.output_text.delta", delta: "Hi" };
      yield {
        type: "response.incomplete",
        response: {
          id: "resp_cut_off",
          status: "incomplete",
          usage: { output_tokens: 16, input_tokens: 13, total_tokens: 29 },
        },
      };
    }
    mockResponsesCreate.mockResolvedValueOnce(streamCutOffAtTheTokenLimit());

    const onUsageData = vi.fn();
    const onResponseId = vi.fn();

    await makeOpenAIResponsesRequest(
      messages,
      mockUpdateTextUI,
      "gpt-4",
      "test-token",
      undefined, // tags
      undefined, // signal
      undefined, // onReasoningContent
      undefined, // onTimingData
      onUsageData,
      undefined, // traceId
      undefined, // vector_store_ids
      undefined, // guardrails
      undefined, // policies
      undefined, // selectedMCPServers
      undefined, // previousResponseId
      onResponseId,
    );

    expect(onResponseId).toHaveBeenCalledWith("resp_cut_off");
    expect(onUsageData).toHaveBeenCalledWith({ completionTokens: 16, promptTokens: 13, totalTokens: 29 }, "");
  });

  it("rejects a failed Responses stream even after receiving text", async () => {
    async function* failedStream() {
      yield { type: "response.output_text.delta", delta: "Partial reply" };
      yield {
        type: "response.failed",
        response: { id: "resp_failed", error: { message: "The upstream stopped responding" } },
      };
    }
    mockResponsesCreate.mockResolvedValueOnce(failedStream());

    await expect(makeOpenAIResponsesRequest(messages, mockUpdateTextUI, "gpt-4", "test-token")).rejects.toThrow(
      "The upstream stopped responding",
    );
    expect(mockUpdateTextUI).toHaveBeenCalledWith("assistant", "Partial reply", "gpt-4");
  });

  it("should omit cost when the proxy reports none", async () => {
    const onUsageData = vi.fn();

    await makeOpenAIResponsesRequest(
      messages,
      mockUpdateTextUI,
      "gpt-4",
      "test-token",
      undefined,
      undefined,
      undefined,
      undefined,
      onUsageData,
    );

    expect(onUsageData).toHaveBeenCalledWith(expect.not.objectContaining({ cost: expect.anything() }), "");
  });

  it("should omit cost when the proxy reports a non-numeric cost", async () => {
    async function* streamWithNonNumericCost() {
      yield {
        type: "response.completed",
        response: {
          id: "resp_non_numeric_cost",
          usage: { output_tokens: 12, input_tokens: 12, total_tokens: 24, cost: "not-a-number" },
        },
      };
    }
    mockResponsesCreate.mockResolvedValueOnce(streamWithNonNumericCost());

    const onUsageData = vi.fn();

    await makeOpenAIResponsesRequest(
      messages,
      mockUpdateTextUI,
      "gpt-4",
      "test-token",
      undefined,
      undefined,
      undefined,
      undefined,
      onUsageData,
    );

    expect(onUsageData).toHaveBeenCalledWith(expect.not.objectContaining({ cost: expect.anything() }), "");
  });

  it("should omit cost when the proxy reports a blank cost", async () => {
    async function* streamWithBlankCost() {
      yield {
        type: "response.completed",
        response: {
          id: "resp_blank_cost",
          usage: { output_tokens: 12, input_tokens: 12, total_tokens: 24, cost: "  " },
        },
      };
    }
    mockResponsesCreate.mockResolvedValueOnce(streamWithBlankCost());

    const onUsageData = vi.fn();

    await makeOpenAIResponsesRequest(
      messages,
      mockUpdateTextUI,
      "gpt-4",
      "test-token",
      undefined,
      undefined,
      undefined,
      undefined,
      onUsageData,
    );

    expect(onUsageData).toHaveBeenCalledWith(expect.not.objectContaining({ cost: expect.anything() }), "");
  });

  it("should replay MCP output items as events for a non-streaming response", async () => {
    mockResponsesCreate.mockReturnValueOnce(
      nonStreamingResponse({
        id: "resp_789",
        output: [
          { type: "mcp_call", id: "mcp_1", name: "search_docs", arguments: "{}", output: "found it" },
          { type: "message", content: [{ type: "output_text", text: "Answer" }] },
        ],
        usage: { output_tokens: 1, input_tokens: 1, total_tokens: 2 },
      }),
    );

    const onMCPEvent = vi.fn();
    const onUsageData = vi.fn();

    await makeOpenAIResponsesRequest(
      messages,
      mockUpdateTextUI,
      "gpt-4",
      "test-token",
      undefined, // tags
      undefined, // signal
      undefined, // onReasoningContent
      undefined, // onTimingData
      onUsageData,
      undefined, // traceId
      undefined, // vector_store_ids
      undefined, // guardrails
      undefined, // policies
      undefined, // selectedMCPServers
      undefined, // previousResponseId
      undefined, // onResponseId
      onMCPEvent,
      undefined, // codeInterpreterEnabled
      undefined, // onCodeInterpreterResult
      undefined, // customBaseUrl
      undefined, // mcpServers
      undefined, // mcpServerToolRestrictions
      undefined, // mcpToolsets
      false, // streamingEnabled
    );

    expect(onMCPEvent).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "response.output_item.done",
        item_id: "mcp_1",
        item: expect.objectContaining({ type: "mcp_call", name: "search_docs", output: "found it" }),
      }),
    );
    expect(onUsageData).toHaveBeenCalledWith(expect.anything(), "search_docs");
  });

  it("should configure MCP tools per server with restrictions", async () => {
    const selectedMCPServers = ["server-1", "server-2"];
    const mcpServers = [
      {
        server_id: "server-1",
        alias: "alpha",
        server_name: "Alpha",
        url: "http://example.com",
        created_at: "2024-01-01",
        created_by: "test",
        updated_at: "2024-01-01",
        updated_by: "test",
      },
      {
        server_id: "server-2",
        server_name: "Beta",
        url: "http://example.com",
        created_at: "2024-01-01",
        created_by: "test",
        updated_at: "2024-01-01",
        updated_by: "test",
      },
    ];
    const mcpServerToolRestrictions: Record<string, string[]> = {
      "server-1": ["toolA"],
      "server-2": ["toolB", "toolC"],
    };

    await makeOpenAIResponsesRequest(
      messages,
      mockUpdateTextUI,
      "gpt-4",
      "test-token",
      undefined, // tags
      undefined, // signal
      undefined, // onReasoningContent
      undefined, // onTimingData
      undefined, // onUsageData
      undefined, // traceId
      undefined, // vector_store_ids
      undefined, // guardrails
      undefined, // policies
      selectedMCPServers,
      undefined, // previousResponseId
      undefined, // onResponseId
      undefined, // onMCPEvent
      undefined, // codeInterpreterEnabled
      undefined, // onCodeInterpreterResult
      undefined, // customBaseUrl
      mcpServers,
      mcpServerToolRestrictions,
    );

    const callArgs = mockResponsesCreate.mock.calls[0][0];
    expect(callArgs.tool_choice).toBe("auto");
    expect(openai.OpenAI).toHaveBeenCalledWith(expect.objectContaining({ baseURL: "https://gateway.example.com" }));
    expect(callArgs.tools).toEqual([
      {
        type: "mcp",
        server_label: "Alpha",
        server_url: "litellm_proxy/mcp/Alpha",
        require_approval: "never",
        allowed_tools: ["toolA"],
      },
      {
        type: "mcp",
        server_label: "Beta",
        server_url: "litellm_proxy/mcp/Beta",
        require_approval: "never",
        allowed_tools: ["toolB", "toolC"],
      },
    ]);
  });
});

describe("responses_api reasoning", () => {
  type Run = { reasoning: string; answer: string; timeToFirstToken: number[]; reasoningBeforeFirstToken: string };

  const run = async (streamingEnabled: boolean): Promise<Run> => {
    const reasoningChunks: string[] = [];
    const answerChunks: string[] = [];
    const timeToFirstToken: number[] = [];
    const reasoningAtFirstToken: string[] = [];
    await makeOpenAIResponsesRequest(
      [{ role: "user", content: "What is 3+4?" }],
      (_role, delta) => answerChunks.push(delta),
      "qwen3",
      "test-token",
      undefined,
      undefined,
      (content) => reasoningChunks.push(content),
      (ttft) => {
        timeToFirstToken.push(ttft);
        reasoningAtFirstToken.push(reasoningChunks.join("") + "|" + answerChunks.join(""));
      },
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      streamingEnabled,
    );
    return {
      reasoning: reasoningChunks.join(""),
      answer: answerChunks.join(""),
      timeToFirstToken,
      reasoningBeforeFirstToken: reasoningAtFirstToken[0] ?? "",
    };
  };

  const streamOf = (events: Record<string, unknown>[]) => {
    async function* mockStream() {
      for (const event of events) {
        yield event;
      }
      yield { type: "response.completed", response: { id: "resp_reasoning" } };
    }
    mockResponsesCreate.mockResolvedValue(mockStream());
  };

  afterEach(() => {
    vi.clearAllMocks();
  });

  it("shows streamed reasoning_text deltas and starts the first-token timer on them", async () => {
    streamOf([
      { type: "response.reasoning_text.delta", item_id: "rs_1", content_index: 0, delta: "Add " },
      { type: "response.reasoning_text.delta", item_id: "rs_1", content_index: 0, delta: "them" },
      { type: "response.output_text.delta", delta: "7" },
    ]);

    const result = await run(true);

    expect(result.reasoning).toBe("Add them");
    expect(result.answer).toBe("7");
    expect(result.timeToFirstToken).toHaveLength(1);
    expect(result.reasoningBeforeFirstToken).toBe("Add |");
  });

  it("separates streamed reasoning summary parts and items with a blank line", async () => {
    streamOf([
      { type: "response.reasoning_summary_text.delta", item_id: "rs_1", summary_index: 0, delta: "First" },
      { type: "response.reasoning_summary_text.delta", item_id: "rs_1", summary_index: 0, delta: " part" },
      { type: "response.reasoning_summary_text.delta", item_id: "rs_1", summary_index: 1, delta: "Second" },
      { type: "response.reasoning_summary_text.delta", item_id: "rs_2", summary_index: 0, delta: "Third" },
    ]);

    await expect(run(true)).resolves.toMatchObject({ reasoning: "First part\n\nSecond\n\nThird" });
  });

  it("still shows the legacy reasoning.delta event", async () => {
    streamOf([{ type: "response.reasoning.delta", delta: "Legacy thought" }]);

    await expect(run(true)).resolves.toMatchObject({ reasoning: "Legacy thought" });
  });

  it("shows non-streamed reasoning content when the summary is empty", async () => {
    mockResponsesCreate.mockReturnValueOnce(
      nonStreamingResponse({
        id: "resp_content",
        output: [
          {
            type: "reasoning",
            summary: [],
            content: [
              { type: "reasoning_text", text: "Add" },
              { type: "reasoning_text", text: "them" },
            ],
          },
          { type: "message", content: [{ type: "output_text", text: "7" }] },
        ],
      }),
    );

    await expect(run(false)).resolves.toMatchObject({ reasoning: "Add\n\nthem", answer: "7" });
  });

  it("prefers the non-streamed reasoning summary over its content", async () => {
    mockResponsesCreate.mockReturnValueOnce(
      nonStreamingResponse({
        id: "resp_summary",
        output: [
          {
            type: "reasoning",
            summary: [{ type: "summary_text", text: "Short summary" }],
            content: [{ type: "reasoning_text", text: "Raw chain" }],
          },
          { type: "reasoning", content: [{ type: "output_text", text: "Second item" }] },
        ],
      }),
    );

    await expect(run(false)).resolves.toMatchObject({ reasoning: "Short summary\n\nSecond item" });
  });
});

describe("responses_api prompt cache usage", () => {
  const captureUsage = async (usage: Record<string, unknown>): Promise<TokenUsage> => {
    async function* mockStream() {
      yield {
        type: "response.completed",
        response: {
          id: "resp_cache",
          usage: { output_tokens: 2, input_tokens: 5000, total_tokens: 5002, ...usage },
        },
      };
    }
    mockResponsesCreate.mockResolvedValue(mockStream());

    const onUsageData = vi.fn();
    await makeOpenAIResponsesRequest(
      [{ role: "user", content: "Hello" }],
      vi.fn(),
      "gpt-4",
      "test-token",
      undefined,
      undefined,
      undefined,
      undefined,
      onUsageData,
    );

    expect(onUsageData).toHaveBeenCalledTimes(1);
    return onUsageData.mock.calls[0][0] as TokenUsage;
  };

  afterEach(() => {
    vi.clearAllMocks();
  });

  it("surfaces read tokens from Responses-shape input_tokens_details", async () => {
    await expect(
      captureUsage({ input_tokens_details: { cached_tokens: 4695, cache_write_tokens: 0 } }),
    ).resolves.toMatchObject({ cacheReadTokens: 4695, promptTokens: 5000 });
  });

  it("surfaces creation tokens from Responses-shape cache writes", async () => {
    await expect(
      captureUsage({ input_tokens_details: { cached_tokens: 0, cache_write_tokens: 4695 } }),
    ).resolves.toMatchObject({ cacheCreationTokens: 4695 });
  });

  it("omits cache fields entirely for a provider that reports none", async () => {
    const usageData = await captureUsage({});

    expect(usageData).not.toHaveProperty("cacheReadTokens");
    expect(usageData).not.toHaveProperty("cacheCreationTokens");
    expect(usageData.promptTokens).toBe(5000);
  });

  it("surfaces reasoning tokens from Responses-shape output_tokens_details", async () => {
    await expect(captureUsage({ output_tokens_details: { reasoning_tokens: 42 } })).resolves.toMatchObject({
      reasoningTokens: 42,
    });
  });

  it("falls back to completion_tokens_details reasoning tokens when output_tokens_details is absent", async () => {
    await expect(captureUsage({ completion_tokens_details: { reasoning_tokens: 17 } })).resolves.toMatchObject({
      reasoningTokens: 17,
    });
  });
});

describe("responses_api response cache", () => {
  const mockUpdateTextUI = vi.fn();
  const messages: MessageType[] = [{ role: "user", content: "Hello" }];

  afterEach(() => {
    vi.clearAllMocks();
  });

  it("flags a non-streaming response-cache hit even though it replays provider prompt-cache usage", async () => {
    mockResponsesCreate.mockReturnValueOnce(
      nonStreamingResponse(
        {
          id: "resp_replayed",
          output: [{ type: "message", content: [{ type: "output_text", text: "Full answer" }] }],
          usage: {
            output_tokens: 2,
            input_tokens: 5000,
            total_tokens: 5002,
            input_tokens_details: { cached_tokens: 4695 },
          },
        },
        { "x-litellm-cache-key": "cache-key-abc" },
      ),
    );

    const onUsageData = vi.fn();

    await makeOpenAIResponsesRequest(
      messages,
      mockUpdateTextUI,
      "gpt-4",
      "test-token",
      undefined, // tags
      undefined, // signal
      undefined, // onReasoningContent
      undefined, // onTimingData
      onUsageData,
      undefined, // traceId
      undefined, // vector_store_ids
      undefined, // guardrails
      undefined, // policies
      undefined, // selectedMCPServers
      undefined, // previousResponseId
      undefined, // onResponseId
      undefined, // onMCPEvent
      undefined, // codeInterpreterEnabled
      undefined, // onCodeInterpreterResult
      undefined, // customBaseUrl
      undefined, // mcpServers
      undefined, // mcpServerToolRestrictions
      undefined, // mcpToolsets
      false, // streamingEnabled
    );

    expect(onUsageData).toHaveBeenCalledWith(
      expect.objectContaining({ cacheReadTokens: 4695, servedFromResponseCache: true }),
      "",
    );
  });

  it("does not flag a non-streaming response that missed the response cache", async () => {
    mockResponsesCreate.mockReturnValueOnce(
      nonStreamingResponse({
        id: "resp_fresh",
        output: [{ type: "message", content: [{ type: "output_text", text: "Full answer" }] }],
        usage: { output_tokens: 2, input_tokens: 5, total_tokens: 7 },
      }),
    );

    const onUsageData = vi.fn();

    await makeOpenAIResponsesRequest(
      messages,
      mockUpdateTextUI,
      "gpt-4",
      "test-token",
      undefined, // tags
      undefined, // signal
      undefined, // onReasoningContent
      undefined, // onTimingData
      onUsageData,
      undefined, // traceId
      undefined, // vector_store_ids
      undefined, // guardrails
      undefined, // policies
      undefined, // selectedMCPServers
      undefined, // previousResponseId
      undefined, // onResponseId
      undefined, // onMCPEvent
      undefined, // codeInterpreterEnabled
      undefined, // onCodeInterpreterResult
      undefined, // customBaseUrl
      undefined, // mcpServers
      undefined, // mcpServerToolRestrictions
      undefined, // mcpToolsets
      false, // streamingEnabled
    );

    expect(onUsageData).toHaveBeenCalledWith(expect.not.objectContaining({ servedFromResponseCache: true }), "");
  });

  it("never flags a streaming response, even when the proxy reports a cache key", async () => {
    async function* mockStream() {
      yield {
        type: "response.completed",
        response: { id: "resp_stream", usage: { output_tokens: 2, input_tokens: 5, total_tokens: 7 } },
      };
    }
    mockResponsesCreate.mockResolvedValueOnce(mockStream());

    const onUsageData = vi.fn();

    await makeOpenAIResponsesRequest(
      messages,
      mockUpdateTextUI,
      "gpt-4",
      "test-token",
      undefined,
      undefined,
      undefined,
      undefined,
      onUsageData,
    );

    expect(onUsageData).toHaveBeenCalledWith(expect.not.objectContaining({ servedFromResponseCache: true }), "");
  });
});

describe("responses_api custom headers", () => {
  afterEach(() => {
    vi.clearAllMocks();
  });

  it("sends custom headers alongside the tags header on the OpenAI client", async () => {
    mockResponsesCreate.mockReturnValueOnce(nonStreamingResponse({ id: "resp_1", output: [] }));

    await makeOpenAIResponsesRequest(
      [{ role: "user", content: "Hello" }],
      vi.fn(),
      "gpt-4",
      "test-token",
      ["team-a"],
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      false,
      undefined,
      { "anthropic-beta": "context-1m-2025-08-07" },
    );

    expect(vi.mocked(openai.OpenAI).mock.calls[0][0]).toMatchObject({
      defaultHeaders: { "x-litellm-tags": "team-a", "anthropic-beta": "context-1m-2025-08-07" },
    });
  });
});

describe("responses_api when the proxy cannot resolve previous_response_id", () => {
  const mockUpdateTextUI = vi.fn();

  beforeEach(() => {
    async function* stream() {
      yield { type: "response.output_text.delta", delta: "Hi" };
      yield { type: "response.completed", response: { id: "resp_123" } };
    }
    mockResponsesCreate.mockResolvedValue(stream());
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  const earlierTurns: MessageType[] = [
    { role: "user", content: "My name is Ada" },
    { role: "assistant", content: "Nice to meet you, Ada" },
  ];
  const followUp: MessageType = { role: "user", content: "What is my name?" };
  const wholeConversation = [
    { role: "user", content: "My name is Ada", type: "message" },
    { role: "assistant", content: "Nice to meet you, Ada", type: "message" },
    { role: "user", content: "What is my name?", type: "message" },
  ];
  const rejection = (status: number, param: string) =>
    openai.APIError.generate(
      status,
      { error: { message: "rejected", type: "invalid_request_error", param, code: String(status) } },
      undefined,
      new Headers(),
    );
  const sendFollowUp = (
    onResponseId: (id: string) => void,
    replayHistory?: () => MessageType[],
    onBackgroundResponse?: (response: unknown) => void,
  ) =>
    makeOpenAIResponsesRequest(
      [followUp],
      mockUpdateTextUI,
      "bridged-model",
      "test-token",
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      "resp_unknown",
      onResponseId,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      true,
      undefined,
      undefined,
      undefined,
      onBackgroundResponse,
      undefined,
      replayHistory,
    );

  it("resends the whole conversation without the id and continues the session from the new response", async () => {
    mockResponsesCreate.mockRejectedValueOnce(rejection(400, "previous_response_id"));
    const onResponseId = vi.fn();

    await sendFollowUp(onResponseId, () => [...earlierTurns, followUp]);

    expect(mockResponsesCreate).toHaveBeenCalledTimes(2);
    expect(mockResponsesCreate.mock.calls[0][0]).toMatchObject({
      previous_response_id: "resp_unknown",
      input: [wholeConversation[2]],
    });
    const replay = mockResponsesCreate.mock.calls[1][0];
    expect(replay).not.toHaveProperty("previous_response_id");
    expect(replay).toMatchObject({ model: "bridged-model", stream: true, input: wholeConversation });
    expect(mockUpdateTextUI).toHaveBeenCalledWith("assistant", "Hi", "bridged-model");
    expect(onResponseId).toHaveBeenCalledWith("resp_123");
  });

  it("resends the whole conversation for a background request", async () => {
    mockPost
      .mockRejectedValueOnce(rejection(400, "previous_response_id"))
      .mockResolvedValueOnce({ id: "resp_background", status: "queued" });
    const onBackgroundResponse = vi.fn();

    await sendFollowUp(vi.fn(), () => [...earlierTurns, followUp], onBackgroundResponse);

    expect(mockPost).toHaveBeenCalledTimes(2);
    const replay = mockPost.mock.calls[1][1].body;
    expect(replay).not.toHaveProperty("previous_response_id");
    expect(replay).toMatchObject({ background: true, input: wholeConversation });
    expect(onBackgroundResponse).toHaveBeenCalledWith({ id: "resp_background", status: "queued" });
  });

  it.each([
    ["a 400 about another parameter", rejection(400, "model")],
    ["a server error", rejection(500, "previous_response_id")],
  ])("surfaces %s without resending", async (_case, error) => {
    mockResponsesCreate.mockRejectedValueOnce(error);
    const replayHistory = vi.fn(() => [...earlierTurns, followUp]);

    await expect(sendFollowUp(vi.fn(), replayHistory)).rejects.toBe(error);

    expect(mockResponsesCreate).toHaveBeenCalledTimes(1);
    expect(replayHistory).not.toHaveBeenCalled();
  });

  it("surfaces the error when the caller has no conversation to resend", async () => {
    const error = rejection(400, "previous_response_id");
    mockResponsesCreate.mockRejectedValueOnce(error);

    await expect(sendFollowUp(vi.fn())).rejects.toBe(error);

    expect(mockResponsesCreate).toHaveBeenCalledTimes(1);
  });
});
