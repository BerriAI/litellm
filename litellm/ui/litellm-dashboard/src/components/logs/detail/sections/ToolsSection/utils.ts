/**
 * Utility functions for parsing and processing tool data from log entries
 */

import i18n from "@/i18n/i18n";
import { LogEntry } from "../../../types";
import { ParsedTool, ToolDefinition, ToolCall } from "./types";

const webSearchToolTypes = new Set([
  "web_search",
  "web_search_2025_08_26",
  "web_search_preview",
  "web_search_preview_2025_03_11",
]);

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

interface LoggedResponse {
  choices?: unknown;
  content?: unknown;
  tool_calls?: unknown;
  results?: unknown;
  output?: unknown;
}

/**
 * Extract tool calls from response data
 */
function extractToolCallsFromResponse(responseData: LoggedResponse | null | undefined): ToolCall[] {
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

  if (Array.isArray(responseData.output)) {
    const toolCalls = toolCallsFromOutput(responseData.output);
    if (toolCalls.length > 0) return toolCalls;
  }

  // Realtime API format: response.results[].response.output[].type === "function_call"
  if (Array.isArray(responseData.results)) {
    const toolCalls = responseData.results
      .filter((result: any) => result.type === "response.done" && Array.isArray(result.response?.output))
      .flatMap((result: any) => toolCallsFromOutput(result.response.output));
    if (toolCalls.length > 0) return toolCalls;
  }

  return [];
}

interface ResponsesFunctionCallItem {
  type: "function_call";
  call_id?: string;
  name?: string;
  arguments?: string;
}

function isResponsesFunctionCallItem(item: unknown): item is ResponsesFunctionCallItem {
  return typeof item === "object" && item !== null && (item as { type?: unknown }).type === "function_call";
}

function toolCallsFromOutput(output: readonly unknown[]): ToolCall[] {
  return output.filter(isResponsesFunctionCallItem).map((item) => ({
    id: item.call_id || "",
    type: "function",
    function: {
      name: item.name || "",
      arguments: item.arguments || "{}",
    },
  }));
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

  const responseData: LoggedResponse | null | undefined = parseData(log.response);
  const output = responseData?.output;
  const webSearchCalled = Array.isArray(output) && output.some((item) => item?.type === "web_search_call");
  const toolTypes = requestTools.map((tool) => (typeof tool.type === "string" ? tool.type.trim() : ""));
  const webSearchToolCount = toolTypes.filter((type) => webSearchToolTypes.has(type)).length;
  // The output records a search without identifying its tool declaration.
  const webSearchStatus = webSearchCalled && (webSearchToolCount === 1 ? true : null);
  const toolCalls = extractToolCallsFromResponse(responseData);
  // Map tool calls by name for quick lookup
  const toolCallMap = new Map<string, NonNullable<ParsedTool["callData"]>>();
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

  // Parse each tool definition
  // Handle both OpenAI format (tool.function.name) and Anthropic format (tool.name + tool.input_schema)
  return requestTools.map((tool, index) => {
    const declaredName = tool.function?.name || tool.name;
    const type = toolTypes[index];
    const isWebSearch = webSearchToolTypes.has(type);
    const typeLabel = isWebSearch ? i18n.t("logs.detail.tools.webSearch") : type;
    const name = declaredName || typeLabel || i18n.t("logs.detail.tools.fallbackName", { index: index + 1 });
    const description = tool.function?.description || tool.description || "";
    const parameters = tool.function?.parameters || tool.input_schema || {};
    const callData = declaredName ? toolCallMap.get(declaredName) : undefined;

    return {
      index: index + 1,
      name,
      description,
      parameters,
      called: callData !== undefined || (isWebSearch && webSearchStatus),
      callData,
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
