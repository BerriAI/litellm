import { observeResponseHeaders, type ResponseHeadersListener } from "@/lib/http/observeResponseHeaders";
import { guardedFetch } from "@/lib/http/runtime";
import Anthropic from "@anthropic-ai/sdk";
import { MessageType } from "@/components/chat_ui/types";
import { TokenUsage } from "@/components/chat_ui/ResponseMetrics";
import { buildMcpToolBlocks } from "@/components/llm_calls/mcp_tool_blocks";
import { buildPlaygroundHeaders, type CustomHeaders } from "@/components/llm_calls/request_headers";
import { MCPServer, MCPToolset } from "@/components/mcp_tools/types";
import { getGatewayBaseUrl } from "@/components/networking";
import i18n from "@/i18n/i18n";
import { toast } from "@/lib/toast";
import { extractPromptCacheTokens } from "@/utils/promptCacheUsage";

const toTokenUsage = (usage: Anthropic.Usage): TokenUsage => ({
  completionTokens: usage.output_tokens,
  promptTokens: usage.input_tokens,
  totalTokens: usage.input_tokens + usage.output_tokens,
  ...extractPromptCacheTokens(usage),
});

export async function makeAnthropicMessagesRequest(
  messages: MessageType[],
  updateTextUI: (role: string, delta: string, model?: string) => void,
  selectedModel: string,
  accessToken: string | null,
  tags: string[] = [],
  signal?: AbortSignal,
  onReasoningContent?: (content: string) => void,
  onTimingData?: (timeToFirstToken: number) => void,
  onUsageData?: (usage: TokenUsage) => void,
  traceId?: string,
  vector_store_ids?: string[],
  guardrails?: string[],
  policies?: string[],
  selectedMCPServers?: string[],
  customBaseUrl?: string,
  mcpServers?: MCPServer[],
  mcpServerToolRestrictions?: Record<string, string[]>,
  mcpToolsets?: MCPToolset[],
  streamingEnabled: boolean = true,
  customHeaders?: CustomHeaders,
  onResponseHeaders?: ResponseHeadersListener,
) {
  if (!accessToken) {
    throw new Error("Virtual Key is required");
  }

  const isLocal = process.env.NODE_ENV === "development";
  if (isLocal !== true) {
    console.log = function () {};
  }

  const proxyBaseUrl = customBaseUrl || getGatewayBaseUrl();

  const headers = buildPlaygroundHeaders(tags, customHeaders);

  const client = new Anthropic({
    apiKey: accessToken,
    baseURL: proxyBaseUrl,
    dangerouslyAllowBrowser: true,
    defaultHeaders: headers,
    fetch: onResponseHeaders ? observeResponseHeaders(onResponseHeaders) : guardedFetch,
  });

  try {
    const startTime = Date.now();
    let firstTokenReceived = false;

    const requestBody: any = {
      model: selectedModel,
      messages: messages.map((m) => ({ role: m.role, content: m.content })),
      stream: streamingEnabled,
      max_tokens: 1024,
      // @ts-ignore - litellm specific parameter
      litellm_trace_id: traceId,
    };

    const tools = buildMcpToolBlocks({
      selectedMCPServers,
      mcpServers,
      mcpToolsets,
      mcpServerToolRestrictions,
    });
    if (tools.length > 0) requestBody.tools = tools;
    if (vector_store_ids) requestBody.vector_store_ids = vector_store_ids;
    if (guardrails) requestBody.guardrails = guardrails;
    if (policies) requestBody.policies = policies;

    if (!streamingEnabled) {
      const message: Anthropic.Message = await client.messages.create({ ...requestBody, stream: false }, { signal });
      for (const block of message.content) {
        if (block.type === "text") {
          updateTextUI("assistant", block.text, selectedModel);
        } else if (block.type === "thinking" && onReasoningContent) {
          onReasoningContent(block.thinking);
        }
      }
      onUsageData?.(toTokenUsage(message.usage));
      return;
    }

    // Use the streaming helper method for cleaner async iteration
    // @ts-ignore - The SDK types might not include all litellm-specific parameters
    const stream = client.messages.stream(requestBody, { signal });

    for await (const messageStreamEvent of stream) {
      // Process content block deltas
      if (messageStreamEvent.type === "content_block_delta") {
        const delta = messageStreamEvent.delta;

        // Measure time to first token
        if (!firstTokenReceived) {
          firstTokenReceived = true;
          const timeToFirstToken = Date.now() - startTime;
          if (onTimingData) {
            onTimingData(timeToFirstToken);
          }
        }

        // Handle different types of deltas
        if (delta.type === "text_delta") {
          updateTextUI("assistant", delta.text, selectedModel);
        }
        // @ts-ignore - reasoning_content might not be in the official types yet
        else if (delta.type === "reasoning_delta" && onReasoningContent) {
          // @ts-ignore
          onReasoningContent(delta.text);
        }
      }

      // Process usage data from message_delta events
      if (messageStreamEvent.type === "message_delta" && (messageStreamEvent as any).usage && onUsageData) {
        onUsageData(toTokenUsage((messageStreamEvent as any).usage));
      }
    }
  } catch (error) {
    if (signal?.aborted) {
    } else {
      toast.fromError(i18n.t("playground.llmCalls.anthropicMessages.requestFailed", { error: String(error) }));
    }
    throw error;
  }
}
