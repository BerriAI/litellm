/**
 * Utility functions for parsing and processing tool data from log entries
 */

import { parseWebSearchCall } from "../../prettyMessagesUtils";
import i18n from "@/i18n/i18n";
import { LogEntry } from "../../../types";
import { ParsedTool, ToolDefinition, ToolCall } from "./types";

/**
 * Parse raw data that might be a string or object
 */
function parseData(input: any): any {
  if (typeof input === "string") {
    try {
      return JSON.parse(input);
    } catch {
      return input;
    }
  }
  return input;
}

/**
 * Extract tools array from request data
 */
function extractToolsFromRequest(log: LogEntry): ToolDefinition[] {
  // Check proxy_server_request first (most complete), then messages
  const requestData = parseData(log.proxy_server_request || log.messages);

  if (!requestData) return [];

  // Handle array format (messages array)
  if (Array.isArray(requestData)) {
    // Tools are not typically in messages array, return empty
    return [];
  }

  // Handle object format (request body)
  if (typeof requestData === "object" && requestData.tools) {
    return Array.isArray(requestData.tools) ? requestData.tools : [];
  }

  return [];
}

interface ChatMessageToolCallFields {
  tool_calls?: unknown;
  provider_specific_fields?: { server_tool_calls?: unknown } | null;
}

function toolCallList(value: unknown): ToolCall[] {
  return Array.isArray(value) ? value : [];
}

function extractChatMessageToolCalls(message: ChatMessageToolCallFields | undefined): ToolCall[] | null {
  const serverToolCalls = message?.provider_specific_fields?.server_tool_calls;
  const clientToolCalls = message?.tool_calls;
  if (!Array.isArray(serverToolCalls) && !Array.isArray(clientToolCalls)) {
    return null;
  }
  return [...toolCallList(serverToolCalls), ...toolCallList(clientToolCalls)];
}

/**
 * Extract tool calls from response data
 */
function extractToolCallsFromResponse(responseData: Record<string, unknown>): ToolCall[] {
  if (!responseData || typeof responseData !== "object") return [];

  // OpenAI format: response.choices[0].message.tool_calls
  const choices = responseData.choices;
  if (Array.isArray(choices) && choices.length > 0) {
    const chatToolCalls = extractChatMessageToolCalls(choices[0].message);
    if (chatToolCalls) {
      return chatToolCalls;
    }
  }

  // Anthropic format: response.content[].type === "tool_use"
  if (Array.isArray(responseData.content)) {
    const toolUseBlocks = responseData.content.filter((block: any) => block.type === "tool_use");
    if (toolUseBlocks.length > 0) {
      return toolUseBlocks.map((block: any) => ({
        id: block.id,
        type: "function",
        function: {
          name: block.name,
          arguments: JSON.stringify(block.input || {}),
        },
      }));
    }
  }

  // Realtime API format: response.tool_calls (added by spend tracking for realtime calls)
  if (Array.isArray(responseData.tool_calls)) {
    return responseData.tool_calls;
  }

  // Realtime API format: response.results[].response.output[].type === "function_call"
  if (Array.isArray(responseData.results)) {
    const toolCalls: ToolCall[] = [];
    for (const result of responseData.results) {
      if (result.type === "response.done" && result.response?.output) {
        for (const item of result.response.output) {
          if (item.type === "function_call") {
            toolCalls.push({
              id: item.call_id || "",
              type: "function",
              function: {
                name: item.name || "",
                arguments: item.arguments || "{}",
              },
            });
          }
        }
      }
    }
    if (toolCalls.length > 0) return toolCalls;
  }

  return [];
}

/**
 * Parse safe JSON with fallback
 */
function parseSafeJson(jsonString: string): Record<string, any> {
  try {
    return JSON.parse(jsonString);
  } catch {
    return {};
  }
}

/**
 * Main function to parse tools from a log entry
 * Returns an array of tools with their definition and call status
 */
export function parseToolsFromLog(log: LogEntry): ParsedTool[] {
  // Get tools from request
  const requestTools = extractToolsFromRequest(log);

  if (requestTools.length === 0) {
    return [];
  }

  // Get tool calls from response
  const response = parseData(log.response);
  const toolCalls = extractToolCallsFromResponse(response);
  const calledToolNames = new Set(toolCalls.map((tc: ToolCall) => tc.function?.name).filter(Boolean));

  // Map tool calls by name for quick lookup
  const toolCallMap = new Map<string, any>();
  toolCalls.forEach((tc: ToolCall) => {
    const name = tc.function?.name;
    if (name) {
      toolCallMap.set(name, {
        id: tc.id,
        name: name,
        arguments: parseSafeJson(tc.function?.arguments || "{}"),
      });
    }
  });

  const output: unknown = response?.output;
  const searches = Array.isArray(output) ? output.flatMap(parseWebSearchCall) : [];

  // Parse each tool definition
  // Handle both OpenAI format (tool.function.name) and Anthropic format (tool.name + tool.input_schema)
  return requestTools.map((tool: any, index: number) => {
    if (tool.type === "web_search" || tool.type === "web_search_preview") {
      return {
        index: index + 1,
        name: tool.type,
        description: "",
        parameters: {},
        called: searches.length > 0,
        searches,
      };
    }
    const name = tool.function?.name || tool.name || i18n.t("logs.detail.tools.fallbackName", { index: index + 1 });
    const description = tool.function?.description || tool.description || "";
    const parameters = tool.function?.parameters || tool.input_schema || {};

    return {
      index: index + 1,
      name,
      description,
      parameters,
      called: calledToolNames.has(name),
      callData: toolCallMap.get(name),
    };
  });
}

/**
 * Check if a log entry has any tools
 */
export function hasTools(log: LogEntry): boolean {
  const requestTools = extractToolsFromRequest(log);
  return requestTools.length > 0;
}
