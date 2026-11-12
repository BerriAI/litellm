import { endpoint, type GatewayConfig } from "./config.ts";

export type ContentBlock =
  | { readonly type: "text"; readonly text: string }
  | { readonly type: "image_url"; readonly image_url: { readonly url: string } };

export interface WireToolCall {
  readonly id: string;
  readonly type: "function";
  readonly function: { readonly name: string; readonly arguments: string };
}

export type WireMessage =
  | { readonly role: "user"; readonly content: string | readonly ContentBlock[] }
  | { readonly role: "assistant"; readonly content: string | null; readonly tool_calls?: readonly WireToolCall[] }
  | { readonly role: "tool"; readonly tool_call_id: string; readonly content: string };

export interface SourceMessage {
  readonly role: number;
  readonly content: readonly unknown[];
}

export type ChatPart =
  | { readonly kind: "text"; readonly value: string }
  | { readonly kind: "tool_call"; readonly callId: string; readonly name: string; readonly input: object }
  | { readonly kind: "invalid_tool_call"; readonly callId: string; readonly name: string; readonly arguments: string }
  | { readonly kind: "truncated" };

export interface ChatRequest {
  readonly config: GatewayConfig;
  readonly model: string;
  readonly messages: readonly WireMessage[];
  readonly tools?: readonly unknown[];
  readonly toolChoice?: "auto" | "required";
  readonly reasoningEffort?: string;
  readonly signal: AbortSignal;
}

export class GatewayHttpError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

const ROLE_ASSISTANT = 2;
const ERROR_BODY_LIMIT = 300;

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);

const textOf = (part: unknown): string | undefined => (isRecord(part) && typeof part.value === "string" ? part.value : undefined);

const isToolCallPart = (part: unknown): part is { callId: string; name: string; input: unknown } =>
  isRecord(part) && typeof part.callId === "string" && typeof part.name === "string" && "input" in part;

const isToolResultPart = (part: unknown): part is { callId: string; content: readonly unknown[] } =>
  isRecord(part) && typeof part.callId === "string" && Array.isArray(part.content) && !("name" in part);

const isImagePart = (part: unknown): part is { mimeType: string; data: Uint8Array } =>
  isRecord(part) && typeof part.mimeType === "string" && part.mimeType.startsWith("image/") && part.data instanceof Uint8Array;

const imageBlock = (part: { mimeType: string; data: Uint8Array }): ContentBlock => ({
  type: "image_url",
  image_url: { url: `data:${part.mimeType};base64,${Buffer.from(part.data).toString("base64")}` },
});

const joinText = (parts: readonly unknown[]): string => parts.map(textOf).filter((text): text is string => text !== undefined).join("");

const userBlocks = (parts: readonly unknown[]): readonly ContentBlock[] =>
  parts.flatMap((part): ContentBlock[] => {
    const text = textOf(part);
    if (text !== undefined) {
      return [{ type: "text", text }];
    }
    return isImagePart(part) ? [imageBlock(part)] : [];
  });

const toToolCall = (part: { callId: string; name: string; input: unknown }): WireToolCall => ({
  id: part.callId,
  type: "function",
  function: { name: part.name, arguments: JSON.stringify(part.input ?? {}) },
});

const convertOne = (message: SourceMessage): readonly WireMessage[] => {
  const results = message.content.filter(isToolResultPart).map((part): WireMessage => ({ role: "tool", tool_call_id: part.callId, content: joinText(part.content) }));
  if (message.role === ROLE_ASSISTANT) {
    const calls = message.content.filter(isToolCallPart).map(toToolCall);
    const text = joinText(message.content);
    return [{ role: "assistant", content: text === "" && calls.length > 0 ? null : text, ...(calls.length === 0 ? {} : { tool_calls: calls }) }];
  }
  const blocks = userBlocks(message.content);
  const hasImage = blocks.some((block) => block.type === "image_url");
  const userMessage: WireMessage[] = blocks.length === 0 ? [] : [{ role: "user", content: hasImage ? blocks : joinText(message.content) }];
  return [...results, ...userMessage];
};

export const toWireMessages = (messages: readonly SourceMessage[]): readonly WireMessage[] => messages.flatMap(convertOne);

export async function* decodeSse(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  const decoder = new TextDecoder();
  let buffer = "";
  const events = (flushed: boolean): readonly string[] => {
    const normalized = buffer.replace(/\r\n|\r/g, "\n");
    const blocks = normalized.split("\n\n");
    buffer = flushed ? "" : (blocks.pop() ?? "");
    return blocks;
  };
  const payloadOf = (block: string): string | undefined => {
    const lines = block.split("\n").filter((line) => line.startsWith("data:")).map((line) => line.slice(5).replace(/^ /, ""));
    return lines.length === 0 ? undefined : lines.join("\n");
  };
  const reader = body.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      for (const block of events(done)) {
        const payload = payloadOf(block);
        if (payload === "[DONE]") {
          return;
        }
        if (payload !== undefined) {
          yield payload;
        }
      }
      if (done) {
        return;
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
  }
}

interface PendingToolCall {
  readonly index: number;
  readonly callId: string;
  readonly name: string;
  readonly arguments: string;
}

const nonEmpty = (value: unknown): string | undefined => (typeof value === "string" && value !== "" ? value : undefined);

const mergeToolCallDelta = (pending: readonly PendingToolCall[], delta: unknown): readonly PendingToolCall[] => {
  if (!isRecord(delta)) {
    return pending;
  }
  const index = typeof delta.index === "number" ? delta.index : pending.length;
  const id = nonEmpty(delta.id);
  const target = id === undefined ? pending.findLast((call) => call.index === index) : pending.find((call) => call.callId === id);
  const fn = isRecord(delta.function) ? delta.function : {};
  const base: PendingToolCall = target ?? { index, callId: id ?? "", name: "", arguments: "" };
  const merged: PendingToolCall = {
    ...base,
    name: nonEmpty(fn.name) ?? base.name,
    arguments: base.arguments + (typeof fn.arguments === "string" ? fn.arguments : ""),
  };
  return target === undefined ? [...pending, merged] : pending.map((call) => (call === target ? merged : call));
};

const parseArguments = (raw: string): object | undefined => {
  if (raw.trim() === "") {
    return {};
  }
  try {
    const parsed: unknown = JSON.parse(raw);
    return isRecord(parsed) ? parsed : undefined;
  } catch {
    return undefined;
  }
};

const finishToolCall = (call: PendingToolCall): ChatPart => {
  const input = parseArguments(call.arguments);
  return input === undefined
    ? { kind: "invalid_tool_call", callId: call.callId, name: call.name, arguments: call.arguments }
    : { kind: "tool_call", callId: call.callId, name: call.name, input };
};

const errorMessageOf = (chunk: Record<string, unknown>): string | undefined => {
  if (!isRecord(chunk.error)) {
    return undefined;
  }
  return typeof chunk.error.message === "string" ? chunk.error.message : "the gateway reported an error in the stream";
};

const summarize = (body: string): string => {
  const trimmed = body.trim().replace(/\s+/g, " ");
  return trimmed.length > ERROR_BODY_LIMIT ? `${trimmed.slice(0, ERROR_BODY_LIMIT)}...` : trimmed;
};

export const requestBody = (request: ChatRequest): Record<string, unknown> => ({
  model: request.model,
  messages: request.messages,
  stream: true,
  ...(request.tools === undefined || request.tools.length === 0 ? {} : { tools: request.tools, tool_choice: request.toolChoice ?? "auto" }),
  ...(request.reasoningEffort === undefined ? {} : { reasoning_effort: request.reasoningEffort }),
});

export async function* streamChat(request: ChatRequest): AsyncGenerator<ChatPart> {
  const response = await fetch(endpoint(request.config, "v1/chat/completions"), {
    method: "POST",
    headers: { authorization: `Bearer ${request.config.apiKey}`, "content-type": "application/json", accept: "text/event-stream" },
    body: JSON.stringify(requestBody(request)),
    signal: request.signal,
  });
  if (!response.ok) {
    throw new GatewayHttpError(response.status, `The gateway answered ${response.status}: ${summarize(await response.text())}`);
  }
  if (response.body === null) {
    throw new GatewayHttpError(response.status, "The gateway answered without a response body");
  }
  let pending: readonly PendingToolCall[] = [];
  for await (const payload of decodeSse(response.body)) {
    const chunk: unknown = JSON.parse(payload);
    if (!isRecord(chunk)) {
      continue;
    }
    const failure = errorMessageOf(chunk);
    if (failure !== undefined) {
      throw new GatewayHttpError(response.status, failure);
    }
    const choice = Array.isArray(chunk.choices) ? chunk.choices[0] : undefined;
    if (!isRecord(choice)) {
      continue;
    }
    const delta = isRecord(choice.delta) ? choice.delta : {};
    if (nonEmpty(delta.content) !== undefined) {
      yield { kind: "text", value: String(delta.content) };
    }
    pending = (Array.isArray(delta.tool_calls) ? delta.tool_calls : []).reduce(mergeToolCallDelta, pending);
    if (choice.finish_reason === "length") {
      yield { kind: "truncated" };
    }
  }
  for (const call of [...pending].sort((left, right) => left.index - right.index)) {
    yield finishToolCall(call);
  }
}
