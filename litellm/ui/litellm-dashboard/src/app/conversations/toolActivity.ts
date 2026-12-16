import type { DynamicToolUIPart, UIMessage } from "ai";

type MessagePart = UIMessage["parts"][number];

export type MessageSegment =
  | { kind: "text"; text: string; key: number }
  | { kind: "tools"; tools: DynamicToolUIPart[]; key: number };

export type ToolActivityView =
  | { kind: "single"; tool: DynamicToolUIPart }
  | { kind: "summary"; count: number; serverIds: (string | undefined)[] };

export function toolServerId(tool: DynamicToolUIPart): string | undefined {
  const serverId = tool.callProviderMetadata?.litellm?.mcpServerId;
  return typeof serverId === "string" ? serverId : undefined;
}

/** Groups tool calls that run between two pieces of text, ignoring step markers and other unrendered parts. */
export function segmentParts(parts: readonly MessagePart[]): MessageSegment[] {
  const segments: MessageSegment[] = [];
  parts.forEach((part, index) => {
    if (part.type === "text") {
      segments.push({ kind: "text", text: part.text, key: index });
      return;
    }
    if (part.type !== "dynamic-tool") return;
    const last = segments.at(-1);
    if (last?.kind === "tools") last.tools.push(part);
    else segments.push({ kind: "tools", tools: [part], key: index });
  });
  return segments;
}

/** While tools are still running only the latest call shows; once done, several calls collapse into one summary. */
export function toolActivityView(tools: readonly DynamicToolUIPart[], running: boolean): ToolActivityView {
  const latest = tools[tools.length - 1];
  if (running || tools.length === 1) return { kind: "single", tool: latest };
  return { kind: "summary", count: tools.length, serverIds: [...new Set(tools.map(toolServerId))] };
}
