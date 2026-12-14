/**
 * Utility functions for parsing and processing tool data from log entries
 */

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

const HOSTED_CALL_SUFFIX = "_call";

interface ResponsesOutputItem {
  type?: unknown;
  id?: unknown;
  call_id?: unknown;
  name?: unknown;
  arguments?: unknown;
  input?: unknown;
  action?: unknown;
}

const asString = (value: unknown): string => (typeof value === "string" ? value : "");

function namedResponsesToolCall(item: ResponsesOutputItem, serializedArguments: string): ToolCall {
  return {
    id: asString(item.call_id) || asString(item.id),
    type: "function",
    function: { name: asString(item.name), arguments: serializedArguments },
  };
}

function responsesOutputToolCalls(item: ResponsesOutputItem | null | undefined): ToolCall[] {
  const type = asString(item?.type);
  if (!item || !type) return [];
  if (type === "function_call") return [namedResponsesToolCall(item, asString(item.arguments) || "{}")];
  if (type === "custom_tool_call") return [namedResponsesToolCall(item, JSON.stringify({ input: item.input ?? "" }))];
  if (!type.endsWith(HOSTED_CALL_SUFFIX)) return [];
  return [
    {
      id: asString(item.id),
      type,
      function: {
        name: type.slice(0, -HOSTED_CALL_SUFFIX.length),
        arguments: JSON.stringify(item.action ?? {}),
      },
    },
  ];
}

function isHostedToolCall(toolCall: ToolCall): boolean {
  return typeof toolCall.type === "string" && toolCall.type.endsWith(HOSTED_CALL_SUFFIX);
}

type ToolCallData = NonNullable<ParsedTool["callData"]>;

function callDataByName(toolCalls: ToolCall[]): Map<string, ToolCallData> {
  return new Map(
    toolCalls
      .filter((tc) => tc.function?.name)
      .map((tc) => [
        tc.function.name,
        { id: tc.id, name: tc.function.name, arguments: parseSafeJson(tc.function.arguments || "{}") },
      ]),
  );
}

function extractRealtimeResultToolCalls(results: unknown): ToolCall[] {
  if (!Array.isArray(results)) return [];
  const toolCalls: ToolCall[] = [];
  for (const result of results) {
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
  return toolCalls;
}

/**
 * Extract tool calls from response data
 */
function extractToolCallsFromResponse(log: LogEntry): ToolCall[] {
  const responseData = parseData(log.response);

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

  if (Array.isArray(responseData.output)) {
    return responseData.output.flatMap(responsesOutputToolCalls);
  }

  // Realtime API format: response.tool_calls (added by spend tracking for realtime calls)
  if (Array.isArray(responseData.tool_calls)) {
    return responseData.tool_calls;
  }

  // Realtime API format: response.results[].response.output[].type === "function_call"
  return extractRealtimeResultToolCalls(responseData.results);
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

  const toolCalls = extractToolCallsFromResponse(log);
  const functionCalls = callDataByName(toolCalls.filter((tc) => !isHostedToolCall(tc)));
  const hostedCalls = callDataByName(toolCalls.filter(isHostedToolCall));
  const hostedCallFor = (hostedType: string | undefined): ToolCallData | undefined =>
    hostedType ? [...hostedCalls.values()].find((call) => hostedType.startsWith(call.name)) : undefined;

  // Parse each tool definition
  // Handle both OpenAI format (tool.function.name) and Anthropic format (tool.name + tool.input_schema)
  return requestTools.map((tool: any, index: number) => {
    const declaredName = tool.function?.name || tool.name;
    const hostedType = typeof tool.type === "string" && tool.type !== "function" ? tool.type : undefined;
    const name = declaredName || hostedType || i18n.t("logs.detail.tools.fallbackName", { index: index + 1 });
    const description = tool.function?.description || tool.description || "";
    const parameters = tool.function?.parameters || tool.input_schema || {};
    const callData = declaredName ? functionCalls.get(declaredName) : hostedCallFor(hostedType);

    return {
      index: index + 1,
      name,
      description,
      parameters,
      called: callData !== undefined,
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
