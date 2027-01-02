"use client";

import type { DynamicToolUIPart } from "ai";
import { Plug } from "lucide-react";
import Image from "next/image";
import { useState } from "react";
import { useTranslation } from "react-i18next";

import { Tool, ToolCall, ToolContent, ToolHeader } from "@/components/ai-elements/tool";
import { resolveLogoSrc } from "@/lib/assetPaths";
import { toolActivityView, toolServerId } from "./toolActivity";

export type MCPServerChoice = {
  id: string;
  name: string;
  logo_url?: string | null;
  requires_user_oauth?: boolean;
  oauth_connected?: boolean;
};

export function MCPServerIcon({ server }: { server?: MCPServerChoice }) {
  const { t } = useTranslation();
  const [failedSrc, setFailedSrc] = useState<string>();
  const src = resolveLogoSrc(server?.logo_url);
  return server && src && src !== failedSrc ? (
    <Image
      aria-hidden
      src={src}
      alt={t("shell.logo.alt", { name: server.name })}
      width={16}
      height={16}
      unoptimized
      className="size-4 shrink-0 rounded-sm object-contain"
      referrerPolicy="no-referrer"
      onError={() => setFailedSrc(src)}
    />
  ) : (
    <Plug aria-hidden size={16} className="shrink-0" data-testid="mcp-plug" />
  );
}

function ToolCallRow({ tool, servers }: { tool: DynamicToolUIPart; servers: MCPServerChoice[] }) {
  const server = servers.find(({ id }) => id === toolServerId(tool));
  return (
    <ToolCall
      className="chat-picker-trigger w-fit max-w-full"
      title={tool.toolName}
      state={tool.state}
      icon={<MCPServerIcon server={server} />}
    />
  );
}

export function ToolActivity({
  tools,
  servers,
  running,
}: {
  tools: DynamicToolUIPart[];
  servers: MCPServerChoice[];
  running: boolean;
}) {
  const { t } = useTranslation();
  const view = toolActivityView(tools, running);
  if (view.kind === "single") return <ToolCallRow tool={view.tool} servers={servers} />;
  return (
    <Tool className="space-y-1">
      <ToolHeader
        className="chat-picker-trigger w-fit max-w-full"
        title={t("conversationChat.toolsUsed", { count: view.count })}
        icon={
          <span className="chat-avatar-stack" data-testid="tool-avatars">
            {view.serverIds.map((serverId) => (
              <span className="chat-avatar" key={serverId ?? ""}>
                <MCPServerIcon server={servers.find(({ id }) => id === serverId)} />
              </span>
            ))}
          </span>
        }
      />
      <ToolContent className="flex flex-col gap-1 pl-2">
        {tools.map((tool) => (
          <ToolCallRow key={tool.toolCallId} tool={tool} servers={servers} />
        ))}
      </ToolContent>
    </Tool>
  );
}
