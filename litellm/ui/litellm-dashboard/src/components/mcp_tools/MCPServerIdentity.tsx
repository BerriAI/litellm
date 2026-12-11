import { Aperture, FileCode2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import { Logo } from "@/components/molecules/logo/Logo";
import { mcpServerDisplayName, type MCPServer } from "./types";

const nativeServers = {
  "a7f1c3d2-8e4b-4a9e-9c2f-3b5d7e1f4a8c": { name: "LiteLLM Artifacts", icon: FileCode2, description: "artifacts" },
  "5ff0a778-1048-57e6-94bc-2ae2e0f2979d": { name: "LiteLLM Lens", icon: Aperture, description: "lens" },
} as const;

const nativeServer = (server: MCPServer) => nativeServers[server.server_id as keyof typeof nativeServers];

export function serverTitle(server: MCPServer, fallback = server.server_id) {
  return nativeServer(server)?.name ?? mcpServerDisplayName(server, fallback);
}

export function MCPServerDescription({ server }: { server: MCPServer }) {
  const { t } = useTranslation();
  const item = nativeServer(server);
  return item ? t(`mcpServers.inventory.${item.description}`) : server.description;
}

export function MCPServerIcon({ server, className }: { server: MCPServer; className: string }) {
  const Icon = nativeServer(server)?.icon;
  if (Icon) return <Icon className={className} aria-hidden />;
  return <Logo src={server.mcp_info?.logo_url ?? undefined} label={serverTitle(server)} className={className} />;
}
