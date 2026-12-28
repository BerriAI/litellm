import React, { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { type DiscoverableMCPServer, isRefusal, type MCPServer } from "@/components/mcp_tools/types";
import { installMCPServers, registerMcpOAuthClient, updateMCPServer } from "@/components/networking";
import { Label } from "@/components/ui/label";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { toast } from "@/lib/toast";

// The gateway's comparison of two spellings of one address: no default port or trailing slash, host in any case
const addressKey = (url: string | null | undefined) => {
  if (!url || !URL.canParse(url)) return undefined;
  const { protocol, host, pathname, search } = new URL(url);
  return `${protocol}//${host}${pathname.replace(/\/+$/, "")}${search}`;
};

export const isAtCatalogAddress = ({ url }: DiscoverableMCPServer, saved: MCPServer) =>
  addressKey(url) !== undefined && addressKey(saved.url) === addressKey(url);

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

const CLIENT_REGISTRATION = {
  client_name: "LiteLLM Proxy",
  grant_types: ["authorization_code", "refresh_token"],
  response_types: ["code"],
  token_endpoint_auth_method: "none",
};

const opensTo = (server: MCPServer, access: Access, groups: string[]) => {
  const saved = server.mcp_access_groups ?? [];
  if (server.allow_all_keys) return access === "everyone";
  const chosen = access === "groups" ? groups : [];
  return access !== "everyone" && saved.length === chosen.length && saved.every((group) => chosen.includes(group));
};

// Someone else may have added the name meanwhile, and one that still needs a client is not usable yet
const isFreshInstall = (
  { name, oauth_client }: DiscoverableMCPServer,
  response: Awaited<ReturnType<typeof installMCPServers>>,
) => !oauth_client && response?.imported.some((one) => one.name === name);

export const useCatalogInstall = ({ accessToken, accessGroups, onInstalled }: CatalogInstallOptions) => {
  const { t } = useTranslation();
  const [access, setAccess] = useState<Access>("admins");
  const [groups, setGroups] = useState<string[]>([]);
  // Until the admin picks something, the choice says nothing about servers that are already there
  const [hasChosen, setHasChosen] = useState(false);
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
  const [changeProblems, setChangeProblems] = useState<Readonly<Record<string, string>>>({});
  const [signInProblems, setSignInProblems] = useState<Readonly<Record<string, string>>>({});

  const report = (name: string, problem: string | undefined) =>
    setProblems(({ [name]: _solved, ...others }) => (problem ? { ...others, [name]: problem } : others));
  const registrationFailed = (vendor: string, reason: string) =>
    t("mcpServers.catalogInstall.registrationFailed", { vendor, reason });
  const reportSignIn = (server: DiscoverableMCPServer, problem: string | undefined) => {
    const { name } = server;
    setSignInProblems(({ [name]: _solved, ...others }) => (problem ? { ...others, [name]: problem } : others));
    // The catalog was closed while this ran, so no row is left to say it
    if (problem !== undefined && !isShown.current) toast.error(registrationFailed(server.title || name, problem));
  };
  const reportInstalled = (
    server: DiscoverableMCPServer,
    response: Awaited<ReturnType<typeof installMCPServers>>,
    listed: MCPServer[],
  ) => {
    reportSignIn(server, response?.unregistered?.find((one) => one.name === server.name)?.error);
    const isWaiting = namesakesOf(server, listed).some((one) => one.awaits_client_registration);
    if (!isWaiting && isFreshInstall(server, response)) {
      toast.success(t("mcpServers.catalogInstall.addedServer", { server: server.title || server.name }));
    }
  };

  /** True when the gateway has the server and the catalog is still open. A server already there counts. */
  const add = async (server: DiscoverableMCPServer): Promise<boolean> => {
    if (!accessToken) return false;
    const title = server.title || server.name;
    setAdding(server.name);
    // Nobody can use a server that still needs a client, so it starts with admins whatever the picker says
    const granted = server.oauth_client ? "admins" : access;
    const response = await installMCPServers(accessToken, {
      servers: [server.name],
      access_groups: granted === "groups" ? groups : [],
      allow_all_keys: granted === "everyone",
    });
    const refusal = response?.errors[0]?.error;
    // A lost answer may still have added it, so the list is read again then too
    const list = refusal === undefined ? await onInstalled() : undefined;
    setAdding(null);
    // Skipped with no server of this name means another one has its address, so this is not installed
    const listed = list?.data ?? [];
    const isListed = namesakesOf(server, listed).length > 0;
    const reason = refusal ?? (isListed ? undefined : response?.skipped[0]?.reason);
    const problem = response ? reason : t("mcpServers.catalogInstall.requestFailed", { servers: title });
    report(server.name, problem);
    if (problem !== undefined) {
      // The catalog was closed while this ran, so no row is left to say it
      if (!isShown.current) toast.error(response ? `${title}: ${problem}` : problem);
      return false;
    }
    setAdded((current) => new Set([...current, server.name]));
    reportInstalled(server, response, listed);
    return isShown.current;
  };

  const changeAccess = async (server: DiscoverableMCPServer, saved: MCPServer) => {
    if (!accessToken) return;
    const title = server.title || server.name;
    setAdding(server.name);
    const request = {
      server_id: saved.server_id,
      allow_all_keys: access === "everyone",
      mcp_access_groups: access === "groups" ? groups : [],
    };
    const failed = await updateMCPServer(accessToken, request).then(
      () => undefined,
      (error: unknown) => ({ refusal: isRefusal(error) ? error.message : undefined }),
    );
    // A lost reply does not say what happened, so the list does
    await onInstalled();
    setAdding(null);
    const problem = failed && (failed.refusal ?? t("mcpServers.catalogInstall.changeUnconfirmed", { server: title }));
    setChangeProblems(({ [server.name]: _solved, ...others }) =>
      problem ? { ...others, [server.name]: problem } : others,
    );
    if (!failed) toast.success(t("mcpServers.catalogInstall.changed", { server: title }));
    // The catalog was closed while this ran, so no row is left to say it
    else if (!isShown.current) toast.error(failed.refusal === undefined ? problem : `${title}: ${failed.refusal}`);
  };

  const retrySignIn = async (server: DiscoverableMCPServer, saved: MCPServer) => {
    if (!accessToken) return;
    setAdding(server.name);
    const refusal = await registerMcpOAuthClient(accessToken, saved.server_id, CLIENT_REGISTRATION).then(
      () => undefined,
      (error: unknown) => (error instanceof Error ? error.message : String(error)),
    );
    // A placeholder reply saves no client, so the list says whether there is one now
    const list = await onInstalled();
    setAdding(null);
    const isWaiting = list?.data?.some((one) => one.server_id === saved.server_id && one.awaits_client_registration);
    const isRegistered = list?.data !== undefined && !isWaiting;
    const problem = isRegistered
      ? undefined
      : refusal ?? (isWaiting ? t("mcpServers.catalogInstall.noClient") : undefined);
    reportSignIn(server, problem);
  };

  const hasAudience = access !== "groups" || groups.length > 0;
  const audience = {
    admins: t("mcpServers.catalog.changeToAdmins"),
    everyone: t("mcpServers.catalog.changeToEveryone"),
    groups: t("mcpServers.catalog.changeToGroups", { count: groups.length }),
  }[access];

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
        onClick={() => setHasChosen(true)}
        onValueChange={(value) => {
          setAccess(value as Access);
          setHasChosen(true);
        }}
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
    changeAccess,
    retrySignIn,
    signInProblemOf: (name: string, vendor: string) =>
      signInProblems[name] && registrationFailed(vendor, signInProblems[name]),
    changeLabel: (saved: MCPServer) => {
      const offered = hasChosen && hasAudience;
      return offered && !saved.is_config && !opensTo(saved, access, groups) ? audience : undefined;
    },
    isAdded: (name: string) => added.has(name),
    problemOf: (name: string) => problems[name],
    changeProblemOf: (name: string) => changeProblems[name],
    accessPicker,
  };
};
