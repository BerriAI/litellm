import React, { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { MultiSelect } from "@/components/shared/MultiSelect";
import type { DiscoverableMCPServer, MCPServer } from "@/components/mcp_tools/types";
import { installMCPServers } from "@/components/networking";
import { Label } from "@/components/ui/label";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { toast } from "@/lib/toast";

// The gateway skips a catalog server whose name any server holds as alias or server name, in any case
export const namesakesOf = ({ name }: DiscoverableMCPServer, listed: MCPServer[]) =>
  listed.filter((one) => [one.alias, one.server_name].some((held) => held?.toLowerCase() === name.toLowerCase()));

type Access = "admins" | "everyone" | "groups";

const ACCESS_CHOICES = [
  { value: "admins", labelKey: "mcpServers.catalogInstall.access.admins" },
  { value: "everyone", labelKey: "mcpServers.catalogInstall.access.everyone" },
  { value: "groups", labelKey: "mcpServers.catalogInstall.access.groups" },
] as const satisfies readonly { value: Access; labelKey: string }[];

interface CatalogInstallOptions {
  accessToken: string | null;
  accessGroups: string[];
  onInstalled: () => Promise<{ data?: MCPServer[] } | undefined>;
}

export const useCatalogInstall = ({ accessToken, accessGroups, onInstalled }: CatalogInstallOptions) => {
  const { t } = useTranslation();
  const [access, setAccess] = useState<Access>("admins");
  const [groups, setGroups] = useState<string[]>([]);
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
    const response = await installMCPServers(accessToken, {
      servers: [server.name],
      access_groups: access === "groups" ? groups : [],
      allow_all_keys: access === "everyone",
    });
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

  const hasAudience = access !== "groups" || groups.length > 0;

  /** Escape on a closed multi-select empties it, so it must not get the key while groups are chosen. */
  const keepChosenGroups = (event: React.KeyboardEvent) => {
    const closed = (event.target as HTMLElement).getAttribute("aria-expanded") !== "true";
    if (event.key === "Escape" && closed && groups.length > 0) event.stopPropagation();
  };

  const accessPicker = (
    <div className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
      <span id="catalog-access">{t("mcpServers.catalogInstall.access.label")}</span>
      <RadioGroup
        aria-labelledby="catalog-access"
        className="flex w-auto flex-wrap gap-4"
        value={access}
        disabled={adding !== null}
        onValueChange={(value) => setAccess(value as Access)}
      >
        {ACCESS_CHOICES.map(({ value, labelKey }) => (
          <Label key={value} className="font-normal">
            <RadioGroupItem value={value} />
            {t(labelKey)}
          </Label>
        ))}
      </RadioGroup>
      {access === "groups" && (
        <div className="min-w-56 flex-1" onKeyDownCapture={keepChosenGroups}>
          <MultiSelect
            options={accessGroups.map((group) => ({ label: group, value: group }))}
            value={groups}
            disabled={adding !== null}
            onValueChange={setGroups}
            placeholder={t("mcpServers.catalogInstall.access.groupsPlaceholder")}
            allowCustomValues
          />
        </div>
      )}
    </div>
  );

  return {
    add,
    adding,
    canAdd: accessToken !== null && adding === null && hasAudience,
    isAdded: (name: string) => added.has(name),
    problemOf: (name: string) => problems[name],
    accessPicker,
  };
};
