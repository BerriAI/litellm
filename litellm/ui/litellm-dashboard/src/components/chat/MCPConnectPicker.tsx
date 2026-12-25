import React, { useEffect, useRef, useState } from "react";
import { Loader2, Plug } from "lucide-react";
import { useTranslation } from "react-i18next";
import { useRolesEnabled } from "@/app/(dashboard)/hooks/uiSettings/useRolesEnabled";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { Skeleton } from "@/components/ui/skeleton";
import { Logo } from "@/components/molecules/logo/Logo";
import { fetchMCPServers } from "../networking";
import { MCPServer, mcpServerDisplayName } from "../mcp_tools/types";
import type { DiscoveryFailure, useChatToolDiscovery } from "./useChatToolDiscovery";

interface Props {
  accessToken: string;
  discoverTools: ReturnType<typeof useChatToolDiscovery>;
  selectedServers: string[];
  onChange: React.Dispatch<React.SetStateAction<string[]>>;
}

type ToolState = "checking" | DiscoveryFailure;

const MCPConnectPicker: React.FC<Props> = ({ accessToken, discoverTools, selectedServers, onChange }) => {
  const { t } = useTranslation();
  const [catalog, setCatalog] = useState<MCPServer[] | "loading" | "failed">("loading");
  const [attempt, setAttempt] = useState(0);
  const [toolStates, setToolStates] = useState<Record<string, ToolState | undefined>>({});
  const pendingDiscovery = useRef(new Set<string>());
  // A role adds servers to the plain list that the person cannot call. The connected app view leaves them out.
  const callableOnly = useRolesEnabled();

  useEffect(() => {
    let cancelled = false;

    fetchMCPServers(accessToken, undefined, callableOnly).then(
      (data) => {
        if (cancelled) return;
        setCatalog(Array.isArray(data) ? data : data?.data ?? []);
      },
      () => {
        if (!cancelled) setCatalog("failed");
      },
    );

    return () => {
      cancelled = true;
    };
  }, [accessToken, attempt, callableOnly]);

  const toggle = async (server: MCPServer) => {
    const name = server.server_name ?? server.alias ?? server.server_id;
    const id = server.server_id;
    if (selectedServers.includes(name)) {
      onChange((current) => current.filter((value) => value !== name));
      return;
    }

    const pending = pendingDiscovery.current;
    if (pending.has(id)) return;
    pending.add(id);
    setToolStates((current) => ({ ...current, [id]: "checking" }));
    const result = await discoverTools(id);
    pending.delete(id);
    if (result === "superseded") return;
    if (result === "available") {
      setToolStates((current) => ({ ...current, [id]: undefined }));
      onChange((current) => (current.includes(name) ? current : [...current, name]));
      return;
    }
    setToolStates((current) => ({ ...current, [id]: result }));
  };

  return (
    <div className="min-h-0 overflow-y-auto pt-1">
      <p className="px-2 py-1.5 text-xs font-medium text-muted-foreground">{t("chat.shell.integrations")}</p>
      {catalog === "loading" && (
        <div className="space-y-2 px-2 py-2">
          <Skeleton className="h-4 w-28" />
          <Skeleton className="h-3 w-44" />
        </div>
      )}
      {catalog === "failed" && (
        <div className="flex items-center justify-between gap-2 px-2 pb-1 text-xs text-muted-foreground">
          <span role="status">{t("chat.mcpConnectPicker.loadFailed")}</span>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => {
              setCatalog("loading");
              setAttempt((current) => current + 1);
            }}
          >
            {t("chat.mcpConnectPicker.retry")}
          </Button>
        </div>
      )}
      {Array.isArray(catalog) && catalog.length === 0 && (
        <p className="px-2 pb-2 text-xs text-muted-foreground">{t("chat.mcpConnectPicker.noServers")}</p>
      )}
      {Array.isArray(catalog) &&
        catalog.map((server) => {
          const id = server.server_id;
          const title = mcpServerDisplayName(server);
          const description = server.description || server.mcp_info?.description;
          const selected = selectedServers.includes(server.server_name ?? server.alias ?? id);
          const state = toolStates[id];
          const error =
            state && state !== "checking" ? t(`chat.mcpConnectPicker.${state}`, { serverName: title }) : undefined;

          return (
            <label
              key={id}
              htmlFor={`chat-tool-${id}`}
              className="flex w-full cursor-pointer items-center gap-3 rounded-md px-2 py-2 text-left hover:bg-muted focus-within:ring-2 focus-within:ring-ring"
            >
              <span className="mt-0.5 size-4 shrink-0 self-start text-muted-foreground">
                {state === "checking" && <Loader2 className="size-4 animate-spin" />}
                {state !== "checking" &&
                  (server.mcp_info?.logo_url ? (
                    <Logo src={server.mcp_info.logo_url} label={title} className="size-4 object-contain" />
                  ) : (
                    <Plug className="size-4" />
                  ))}
              </span>
              <span className="min-w-0 flex-1">
                <span id={`tool-title-${id}`} className="block break-words font-medium">
                  {title}
                </span>
                {(description || error) && (
                  <span
                    id={`tool-description-${id}`}
                    className="mt-0.5 block break-words text-xs font-normal text-muted-foreground"
                  >
                    {description}
                    {error && (
                      <span role="status" className="block text-destructive">
                        {error}
                      </span>
                    )}
                  </span>
                )}
              </span>
              <Switch
                id={`chat-tool-${id}`}
                size="sm"
                aria-labelledby={`tool-title-${id}`}
                aria-describedby={description || error ? `tool-description-${id}` : undefined}
                checked={selected}
                disabled={state === "checking"}
                aria-busy={state === "checking"}
                onCheckedChange={() => void toggle(server)}
              />
            </label>
          );
        })}
    </div>
  );
};

export default MCPConnectPicker;
