import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { DiscoverableMCPServer, MCPServer } from "@/components/mcp_tools/types";
import { installMCPServers } from "@/components/networking";
import { toast } from "@/lib/toast";

// The gateway skips a catalog server whose name any server holds as alias or server name, in any case
export const namesakesOf = ({ name }: DiscoverableMCPServer, listed: MCPServer[]) =>
  listed.filter((one) => [one.alias, one.server_name].some((held) => held?.toLowerCase() === name.toLowerCase()));

interface CatalogInstallOptions {
  accessToken: string | null;
  onInstalled: () => Promise<{ data?: MCPServer[] } | undefined>;
}

export const useCatalogInstall = ({ accessToken, onInstalled }: CatalogInstallOptions) => {
  const { t } = useTranslation();
  const [adding, setAdding] = useState<string | null>(null);
  const [added, setAdded] = useState<ReadonlySet<string>>(new Set());
  const [problems, setProblems] = useState<Readonly<Record<string, string>>>({});
  const isShown = useRef(true);
  useEffect(() => {
    isShown.current = true;
    return () => {
      isShown.current = false;
    };
  }, []);

  /** True when the gateway has the server and the catalog is still open. A server already there counts. */
  const add = async (server: DiscoverableMCPServer): Promise<boolean> => {
    if (!accessToken) return false;
    const title = server.title || server.name;
    setAdding(server.name);
    const response = await installMCPServers(accessToken, { servers: [server.name] });
    const refusal = response?.errors[0]?.error;
    // A lost answer may still have added it, so the list is read again then too
    const list = refusal === undefined ? await onInstalled() : undefined;
    setAdding(null);
    // Skipped with no server of this name means another one has its address, so this is not installed
    const isListed = namesakesOf(server, list?.data ?? []).length > 0;
    const reason = refusal ?? (isListed ? undefined : response?.skipped[0]?.reason);
    const problem = response ? reason : t("mcpServers.catalogInstall.requestFailed", { servers: title });
    setProblems(({ [server.name]: _solved, ...others }) => (problem ? { ...others, [server.name]: problem } : others));
    if (problem !== undefined) {
      // The catalog was closed while this ran, so no row is left to say it
      if (!isShown.current) toast.error(response ? `${title}: ${problem}` : problem);
      return false;
    }
    setAdded((current) => new Set([...current, server.name]));
    // One that still needs a client is not usable yet, so nothing says it is installed
    if (!server.oauth_client) toast.success(t("mcpServers.catalogInstall.addedServer", { server: title }));
    return isShown.current;
  };

  return {
    add,
    adding,
    canAdd: accessToken !== null && adding === null,
    isAdded: (name: string) => added.has(name),
    problemOf: (name: string) => problems[name],
  };
};
