/**
 * Tests for tool parsing utilities
 */

import { describe, it, expect } from "vitest";
import { parseToolsFromLog, hasTools } from "./utils";
import { LogEntry } from "../../../types";

describe("ToolsSection utils", () => {
  describe("parseToolsFromLog", () => {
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

    it("should name hosted Responses tools by type and mark tools called from Responses output", () => {
      const log: Partial<LogEntry> = {
        request_id: "test-responses-hosted",
        proxy_server_request: {
          tools: [
            { type: "function", name: "exec_command", description: "Run a command" },
            { type: "function", name: "write_stdin", description: "Write to stdin" },
            { type: "custom", name: "apply_patch" },
            { type: "web_search" },
            { type: "file_search", vector_store_ids: ["vs_1"] },
          ],
        },
        response: {
          output: [
            { type: "reasoning", id: "rs_1", summary: [] },
            { type: "web_search_call", id: "ws_1", status: "completed", action: { type: "search", query: "litellm" } },
            { type: "function_call", id: "fc_1", call_id: "call_1", name: "exec_command", arguments: '{"cmd": "ls"}' },
            { type: "custom_tool_call", id: "ctc_1", call_id: "call_2", name: "apply_patch", input: "*** Begin Patch" },
            { type: "message", role: "assistant", content: [{ type: "output_text", text: "done" }] },
          ],
        },
      };

      const result = parseToolsFromLog(log as LogEntry);

      expect(result.map((tool) => [tool.name, tool.called, tool.callData?.id])).toEqual([
        ["exec_command", true, "call_1"],
        ["write_stdin", false, undefined],
        ["apply_patch", true, "call_2"],
        ["web_search", true, "ws_1"],
        ["file_search", false, undefined],
      ]);
      expect(result[0].callData?.arguments).toEqual({ cmd: "ls" });
      expect(result[2].callData?.arguments).toEqual({ input: "*** Begin Patch" });
      expect(result[3].callData?.arguments).toEqual({ type: "search", query: "litellm" });
    });

    it("should match a versioned hosted tool type to its Responses call and ignore a function sharing the prefix", () => {
      const tools = [
        { type: "web_search_preview" },
        { type: "function", name: "computer" },
        { type: "computer_use_preview" },
      ];
      const logWithOutput = (output: unknown[]): Partial<LogEntry> => ({
        request_id: "test-responses-prefix",
        proxy_server_request: { tools },
        response: { output },
      });

      const searched = parseToolsFromLog(logWithOutput([{ type: "web_search_call", id: "ws_1" }]) as LogEntry);
      const functionCalled = parseToolsFromLog(
        logWithOutput([{ type: "function_call", call_id: "call_1", name: "computer", arguments: "{}" }]) as LogEntry,
      );

      expect(searched.map((tool) => [tool.name, tool.called])).toEqual([
        ["web_search_preview", true],
        ["computer", false],
        ["computer_use_preview", false],
      ]);
      expect(functionCalled.map((tool) => [tool.name, tool.called])).toEqual([
        ["web_search_preview", false],
        ["computer", true],
        ["computer_use_preview", false],
      ]);
      const hostedComputerUsed = parseToolsFromLog(
        logWithOutput([{ type: "computer_call", id: "cu_1", action: { type: "screenshot" } }]) as LogEntry,
      );
      expect(hostedComputerUsed.map((tool) => [tool.name, tool.called])).toEqual([
        ["web_search_preview", false],
        ["computer", false],
        ["computer_use_preview", true],
      ]);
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
