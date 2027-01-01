/**
 * Tests for tool parsing utilities
 */

import { describe, it, expect } from "vitest";
import { parseToolsFromLog, hasTools } from "./utils";
import { LogEntry } from "../../../types";

describe("ToolsSection utils", () => {
  describe("parseToolsFromLog", () => {
    it("should parse tools from request and match with response tool calls", () => {
      const mockLog: LogEntry = {
        request_id: "test-123",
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
          messages: [{ role: "user", content: "What's the weather?" }],
          tools: [
            {
              type: "function",
              function: {
                name: "get_weather",
                description: "Get the current weather",
                parameters: {
                  type: "object",
                  required: ["location"],
                  properties: {
                    location: { type: "string", description: "City name" },
                  },
                },
              },
            },
            {
              type: "function",
              function: {
                name: "search_web",
                description: "Search the web",
                parameters: {
                  type: "object",
                  required: ["query"],
                  properties: {
                    query: { type: "string", description: "Search query" },
                  },
                },
              },
            },
          ],
        }),
        response: JSON.stringify({
          choices: [
            {
              message: {
                tool_calls: [
                  {
                    id: "call_123",
                    type: "function",
                    function: {
                      name: "get_weather",
                      arguments: '{"location": "San Francisco"}',
                    },
                  },
                ],
              },
            },
          ],
        }),
      };

      const tools = parseToolsFromLog(mockLog);

      expect(tools).toHaveLength(2);
      expect(tools[0].name).toBe("get_weather");
      expect(tools[0].called).toBe(true);
      expect(tools[0].callData?.arguments).toEqual({ location: "San Francisco" });
      expect(tools[1].name).toBe("search_web");
      expect(tools[1].called).toBe(false);
    });

    it("should return empty array when no tools in request", () => {
      const mockLog: LogEntry = {
        request_id: "test-456",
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
          messages: [{ role: "user", content: "Hello" }],
        }),
        response: JSON.stringify({
          choices: [{ message: { content: "Hi there!" } }],
        }),
      };

      const tools = parseToolsFromLog(mockLog);

      expect(tools).toHaveLength(0);
    });

    it("should return empty array when no tools in request", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-1",
        messages: [],
        response: {},
      };

      const result = parseToolsFromLog(log as LogEntry);

      expect(result).toEqual([]);
    });

    it("should parse tools from proxy_server_request", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-2",
        proxy_server_request: {
          tools: [
            {
              type: "function",
              function: {
                name: "get_weather",
                description: "Get the current weather",
                parameters: {
                  type: "object",
                  properties: {
                    location: { type: "string" },
                  },
                  required: ["location"],
                },
              },
            },
          ],
        },
        response: {},
      } as any;

      const result = parseToolsFromLog(log as LogEntry);

      expect(result).toHaveLength(1);
      expect(result[0]).toMatchObject({
        index: 1,
        name: "get_weather",
        description: "Get the current weather",
        called: false,
      });
    });

    it("should parse tools from messages object format", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-3",
        messages: {
          tools: [
            {
              type: "function",
              function: {
                name: "search_web",
                description: "Search the web",
              },
            },
          ],
        },
        response: {},
      } as any;

      const result = parseToolsFromLog(log as LogEntry);

      expect(result).toHaveLength(1);
      expect(result[0].name).toBe("search_web");
    });

    it("labels unnamed tools by their request type", () => {
      const log = {
        proxy_server_request: JSON.stringify({
          tools: [
            { type: "web_search", external_web_access: false },
            { type: "web_search_preview_2025_03_11" },
            { type: "web_search_2025_08_26" },
            { type: "file_search" },
            {},
          ],
        }),
      } as LogEntry;

      expect(parseToolsFromLog(log).map((tool) => tool.name)).toEqual([
        "Web search",
        "Web search",
        "Web search",
        "file_search",
        "Tool 5",
      ]);
    });

    it("matches calls by the declared name rather than the display label", () => {
      const log = {
        proxy_server_request: JSON.stringify({
          tools: [{ type: "file_search" }, { type: "function", name: "file_search" }],
        }),
        response: JSON.stringify({
          choices: [{ message: { tool_calls: [{ id: "call_1", function: { name: "file_search" } }] } }],
        }),
      } as LogEntry;

      expect(parseToolsFromLog(log).map((tool) => [tool.name, tool.called])).toEqual([
        ["file_search", false],
        ["file_search", true],
      ]);
    });

    it.each([
      [
        { type: "web_search_call", id: "ws_1", status: "completed", action: { type: "search", query: "weather" } },
        true,
      ],
      [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "See weather.gov" }] }, false],
    ])("uses Responses output to tell whether web search was called (%j)", (item, expectedCalled) => {
      const log = {
        proxy_server_request: JSON.stringify({
          tools: [{ type: "web_search" }, { type: "function", name: "web_search" }],
        }),
        response: JSON.stringify({ object: "response", output: [item] }),
      } as LogEntry;

      expect(parseToolsFromLog(log).map((tool) => [tool.name, tool.called])).toEqual([
        ["Web search", expectedCalled],
        ["web_search", false],
      ]);
    });

    it("should mark tools as called when present in response", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-4",
        proxy_server_request: {
          tools: [
            {
              type: "function",
              function: {
                name: "get_weather",
                description: "Get weather",
              },
            },
            {
              type: "function",
              function: {
                name: "send_email",
                description: "Send email",
              },
            },
          ],
        },
        response: {
          choices: [
            {
              message: {
                tool_calls: [
                  {
                    id: "call_123",
                    type: "function",
                    function: {
                      name: "get_weather",
                      arguments: '{"location": "San Francisco"}',
                    },
                  },
                ],
              },
            },
          ],
        },
      } as any;

      const result = parseToolsFromLog(log as LogEntry);

      expect(result).toHaveLength(2);
      expect(result[0].called).toBe(true);
      expect(result[0].callData).toBeDefined();
      expect(result[0].callData?.arguments).toEqual({
        location: "San Francisco",
      });
      expect(result[1].called).toBe(false);
      expect(result[1].callData).toBeUndefined();
    });

    it("should mark Claude server tools as called from provider_specific_fields.server_tool_calls", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-server-tools",
        proxy_server_request: {
          tools: [
            { type: "web_search_20250305", name: "web_search", max_uses: 3 },
            { type: "function", function: { name: "get_weather", description: "Get weather" } },
            { type: "function", function: { name: "send_email", description: "Send email" } },
          ],
        },
        response: {
          choices: [
            {
              message: {
                tool_calls: [
                  {
                    id: "toolu_01Weather",
                    type: "function",
                    function: { name: "get_weather", arguments: '{"location": "Paris"}' },
                  },
                ],
                provider_specific_fields: {
                  server_tool_calls: [
                    {
                      id: "srvtoolu_01Search",
                      type: "function",
                      function: { name: "web_search", arguments: '{"query": "paris weather"}' },
                    },
                  ],
                },
              },
            },
          ],
        },
      };

      const result = parseToolsFromLog(log as LogEntry);

      expect(result.map((tool) => [tool.name, tool.called, tool.callData?.id])).toEqual([
        ["web_search", true, "srvtoolu_01Search"],
        ["get_weather", true, "toolu_01Weather"],
        ["send_email", false, undefined],
      ]);
      expect(result[0].callData?.arguments).toEqual({ query: "paris weather" });
    });

    it("should handle string format request and response", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-5",
        proxy_server_request: JSON.stringify({
          tools: [
            {
              type: "function",
              function: {
                name: "calculate",
              },
            },
          ],
        }),
        response: JSON.stringify({
          choices: [
            {
              message: {
                tool_calls: [
                  {
                    id: "call_456",
                    type: "function",
                    function: {
                      name: "calculate",
                      arguments: '{"x": 5}',
                    },
                  },
                ],
              },
            },
          ],
        }),
      } as any;

      const result = parseToolsFromLog(log as LogEntry);

      expect(result).toHaveLength(1);
      expect(result[0].called).toBe(true);
    });

    it("should handle tools with no description or parameters", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-6",
        proxy_server_request: {
          tools: [
            {
              type: "function",
              function: {
                name: "minimal_tool",
              },
            },
          ],
        },
        response: {},
      } as any;

      const result = parseToolsFromLog(log as LogEntry);

      expect(result).toHaveLength(1);
      expect(result[0]).toMatchObject({
        index: 1,
        name: "minimal_tool",
        description: "",
        parameters: {},
        called: false,
      });
    });

    it("should handle invalid JSON in tool call arguments gracefully", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-7",
        proxy_server_request: {
          tools: [
            {
              type: "function",
              function: {
                name: "test_tool",
              },
            },
          ],
        },
        response: {
          choices: [
            {
              message: {
                tool_calls: [
                  {
                    id: "call_789",
                    type: "function",
                    function: {
                      name: "test_tool",
                      arguments: "invalid json",
                    },
                  },
                ],
              },
            },
          ],
        },
      } as any;

      const result = parseToolsFromLog(log as LogEntry);

      expect(result).toHaveLength(1);
      expect(result[0].called).toBe(true);
      expect(result[0].callData?.arguments).toEqual({});
    });

    it("should assign correct indices to multiple tools", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-8",
        proxy_server_request: {
          tools: [
            { type: "function", function: { name: "tool1" } },
            { type: "function", function: { name: "tool2" } },
            { type: "function", function: { name: "tool3" } },
          ],
        },
        response: {},
      } as any;

      const result = parseToolsFromLog(log as LogEntry);

      expect(result).toHaveLength(3);
      expect(result[0].index).toBe(1);
      expect(result[1].index).toBe(2);
      expect(result[2].index).toBe(3);
    });

    it("should parse tool calls from realtime API response with tool_calls field", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-realtime-1",
        proxy_server_request: {
          tools: [
            {
              type: "function",
              name: "get_weather",
              description: "Get current weather",
            },
          ],
        },
        response: {
          results: [],
          usage: {},
          tool_calls: [
            {
              id: "call_abc",
              type: "function",
              function: {
                name: "get_weather",
                arguments: '{"location": "Paris"}',
              },
            },
          ],
        },
      } as any;

      const result = parseToolsFromLog(log as LogEntry);

      expect(result).toHaveLength(1);
      expect(result[0].name).toBe("get_weather");
      expect(result[0].called).toBe(true);
      expect(result[0].callData?.arguments).toEqual({ location: "Paris" });
    });

    it("should parse tool calls from realtime response.done events", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-realtime-2",
        proxy_server_request: {
          tools: [
            {
              type: "function",
              name: "get_weather",
              description: "Get current weather",
            },
          ],
        },
        response: {
          results: [
            { type: "session.created", session: {} },
            {
              type: "response.done",
              response: {
                output: [
                  {
                    type: "function_call",
                    call_id: "call_xyz",
                    name: "get_weather",
                    arguments: '{"location": "Tokyo"}',
                  },
                ],
              },
            },
          ],
          usage: {},
        },
      } as any;

      const result = parseToolsFromLog(log as LogEntry);

      expect(result).toHaveLength(1);
      expect(result[0].name).toBe("get_weather");
      expect(result[0].called).toBe(true);
      expect(result[0].callData?.arguments).toEqual({ location: "Tokyo" });
    });

    it("should parse tool calls from a Responses API response output", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-responses-1",
        proxy_server_request: {
          tools: [
            { type: "function", function: { name: "get_weather", description: "Get current weather" } },
            { type: "function", function: { name: "get_time", description: "Get current time" } },
          ],
        },
        response: {
          object: "response",
          output: [
            { type: "reasoning", summary: [] },
            {
              type: "function_call",
              call_id: "call_abc",
              name: "get_weather",
              arguments: '{"location": "Paris"}',
            },
          ],
        },
      } as any;

      const result = parseToolsFromLog(log as LogEntry);

      expect(result.map((tool) => [tool.name, tool.called])).toEqual([
        ["get_weather", true],
        ["get_time", false],
      ]);
      expect(result[0].callData).toEqual({ id: "call_abc", name: "get_weather", arguments: { location: "Paris" } });
    });
  });

  describe("hasTools", () => {
    it("should return false when no tools in request", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-9",
        messages: [],
        response: {},
      };

      expect(hasTools(log as LogEntry)).toBe(false);
    });

    it("should return true when tools present in request", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-10",
        proxy_server_request: {
          tools: [
            {
              type: "function",
              function: {
                name: "test_tool",
              },
            },
          ],
        },
        response: {},
      } as any;

      expect(hasTools(log as LogEntry)).toBe(true);
    });
  });
});
