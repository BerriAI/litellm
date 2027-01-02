import { Check } from "lucide-react";
import React, { useRef } from "react";
import { useTranslation } from "react-i18next";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import type { DiscoverableMCPServer, MCPServer } from "@/components/mcp_tools/types";
import { Button } from "@/components/ui/button";
import { isAtCatalogAddress, namesakesOf, useCatalogInstall } from "./CatalogInstall";

type VendorClientOf = NonNullable<DiscoverableMCPServer["oauth_client"]>;

interface CatalogServersProps {
  accessToken: string | null;
  servers: DiscoverableMCPServer[];
  existing: MCPServer[];
  accessGroups: string[];
  showProxyUrlWarning: boolean;
  renderLogo: (server: DiscoverableMCPServer) => React.ReactNode;
  categoryLabel: (category: string) => string;
  onInstalled: () => Promise<{ data?: MCPServer[] } | undefined>;
  onOpenForm: (server: DiscoverableMCPServer) => void;
  onAddClient: (client: VendorClientOf) => void;
}

const isReady = (server: DiscoverableMCPServer) => server.one_click === true && !server.oauth_client;

interface RowProps {
  server: DiscoverableMCPServer;
  logo: React.ReactNode;
  need?: string;
  problem?: string;
  onOpenForm: () => void;
  children: React.ReactNode;
}

const Row: React.FC<RowProps> = ({ server, logo, need, problem, onOpenForm, children }) => {
  const name = useRef<HTMLButtonElement>(null);
  return (
    <div className="rounded-md px-2.5 py-1.5 hover:bg-accent">
      <div className="flex min-h-7 min-w-0 flex-wrap items-center gap-y-1">
        {logo}
        <div className="mr-3 min-w-32 flex-1">
          <button
            ref={name}
            type="button"
            className="block max-w-full cursor-pointer truncate text-left text-sm hover:underline"
            onClick={onOpenForm}
          >
            {server.title || server.name}
          </button>
          {need && (
            <span title={need} className="block truncate text-xs text-muted-foreground">
              {need}
            </span>
          )}
        </div>
        {/* A pressed button can go away once its work is done, so the row's name takes the focus */}
        <div className="contents" onClickCapture={() => name.current?.focus()}>
          {children}
        </div>
      </div>
      {problem && (
        <p role="alert" className="mt-1 text-xs text-destructive">
          {problem}
        </p>
      )}
    </div>
  );
};

interface RegisterButtonProps {
  title: string;
  hasFailed: boolean;
  isRegistering: boolean;
  disabled: boolean;
  onClick: () => void;
}

const RegisterButton: React.FC<RegisterButtonProps> = ({ title, hasFailed, isRegistering, disabled, onClick }) => {
  const { t } = useTranslation();
  const label = t(hasFailed ? "mcpServers.catalogInstall.retry" : "mcpServers.catalogInstall.register");
  return (
    <Button
      size="xs"
      variant="outline"
      className="ml-2"
      aria-label={`${label} ${title}`}
      disabled={disabled}
      onClick={onClick}
    >
      {isRegistering ? t("mcpServers.catalogInstall.registering") : label}
    </Button>
  );
};

interface SectionProps {
  title: string;
  description: string;
  options?: React.ReactNode;
  children: React.ReactNode;
}

const byCategory = (servers: DiscoverableMCPServer[]) => {
  const names = [...new Set(servers.map((server) => server.category || "Other"))];
  return names.map((name) => ({ name, servers: servers.filter((server) => (server.category || "Other") === name) }));
};

const Section: React.FC<SectionProps> = (section) => (
  <section aria-label={section.title} className="mb-6">
    <h3 className="text-sm font-semibold">{section.title}</h3>
    <p className="mb-2 text-xs text-muted-foreground">{section.description}</p>
    {section.options}
    <div className="border-t border-border">{section.children}</div>
  </section>
);

export const CatalogServers: React.FC<CatalogServersProps> = (props) => {
  const { accessToken, servers, existing, accessGroups, onInstalled, onOpenForm, onAddClient, renderLogo } = props;
  const { t } = useTranslation();
  const install = useCatalogInstall({ accessToken, accessGroups, onInstalled });

  const lacksClient = ({ name }: DiscoverableMCPServer) => existing.some((one) => one.needs_oauth_client === name);
  // A config file server gets its client in that file, so the catalog has nothing to offer it
  const waitsOnConfig = ({ name }: DiscoverableMCPServer) => {
    const waiting = existing.filter((one) => one.needs_oauth_client === name);
    return waiting.length > 0 && waiting.every((one) => one.is_config);
  };
  const isDone = (server: DiscoverableMCPServer) =>
    !lacksClient(server) && (install.isAdded(server.name) || namesakesOf(server, existing).length > 0);

  /** Who the server's own settings open it to. Access given to a team or key is not in the list, so it is not named. */
  const doneLabel = (saved: MCPServer | undefined) => {
    if (!saved) return t("mcpServers.catalog.added");
    if (saved.allow_all_keys) return t("mcpServers.catalog.addedForEveryone");
    const count = saved.mcp_access_groups?.length ?? 0;
    return count > 0 ? t("mcpServers.catalog.addedForGroups", { count }) : t("mcpServers.catalog.addedForAdmins");
  };

  const needOf = (server: DiscoverableMCPServer) => {
    if (waitsOnConfig(server)) return t("mcpServers.serverCard.oauthClient.configHint");
    if (server.oauth_client) return t("mcpServers.catalog.needs.client", { vendor: server.oauth_client.vendor_name });
    if (server.self_hosted) return t("mcpServers.catalog.needs.url");
    if (server.url) return t("mcpServers.catalog.needs.localhost");
    return server.env_vars?.length ? t("mcpServers.catalog.needs.keys") : t("mcpServers.catalog.needs.command");
  };

  const setUp = async (server: DiscoverableMCPServer) => {
    if (!server.oauth_client) return onOpenForm(server);
    if (lacksClient(server) || (await install.add(server))) onAddClient(server.oauth_client);
  };

  const row = (server: DiscoverableMCPServer, need?: string) => {
    const title = server.title || server.name;
    const namesakes = namesakesOf(server, existing);
    const saved = namesakes.at(0);
    const only = namesakes.length === 1;
    const change = saved && only && isAtCatalogAddress(server, saved) ? install.changeLabel(saved) : undefined;
    const label = need ? "mcpServers.catalog.setUp" : "mcpServers.catalog.add";
    const waiting = isDone(server) ? namesakes.find((one) => one.awaits_client_registration) : undefined;
    const doneNeed = waiting && t("mcpServers.catalogInstall.unregistered");
    const signInProblem = install.signInProblemOf(server.name, title);
    const doneProblem = signInProblem || install.changeProblemOf(server.name);
    return (
      <Row
        key={server.name}
        server={server}
        logo={renderLogo(server)}
        need={isDone(server) ? doneNeed : need}
        problem={isDone(server) ? doneProblem : install.problemOf(server.name)}
        onOpenForm={() => onOpenForm(server)}
      >
        {isDone(server) ? (
          <>
            <span className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
              <Check aria-hidden className="size-3.5" />
              {doneLabel(saved)}
            </span>
            {saved && change && (
              <Button
                size="xs"
                variant="outline"
                className="ml-2"
                aria-label={`${title}: ${change}`}
                disabled={install.adding !== null}
                onClick={() => void install.changeAccess(server, saved)}
              >
                {install.adding === server.name ? t("mcpServers.catalogInstall.changing") : change}
              </Button>
            )}
            {waiting && (
              <RegisterButton
                title={title}
                hasFailed={Boolean(signInProblem)}
                isRegistering={install.adding === server.name}
                disabled={install.adding !== null}
                onClick={() => void install.retrySignIn(server, waiting)}
              />
            )}
          </>
        ) : (
          !waitsOnConfig(server) && (
            <Button
              size="xs"
              variant={need ? "outline" : "default"}
              aria-label={`${t(label)} ${title}`}
              disabled={need ? install.adding !== null : !install.canAdd}
              onClick={() => void (need ? setUp(server) : install.add(server))}
            >
              {install.adding === server.name ? t("mcpServers.catalogInstall.adding") : t(label)}
            </Button>
          )
        )}
      </Row>
    );
  };

  const grouped = (section: DiscoverableMCPServer[], rowOf: (server: DiscoverableMCPServer) => React.ReactNode) =>
    byCategory(section).map(({ name, servers: members }) => (
      <div key={name} className="pt-3">
        <h4 className="px-2.5 pb-1 text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
          {props.categoryLabel(name)}
        </h4>
        <div className="grid grid-cols-1 gap-x-4 lg:grid-cols-2">{members.map(rowOf)}</div>
      </div>
    ));

  const ready = servers.filter(isReady);
  const needsSetup = servers.filter((server) => !isReady(server));
  return (
    <>
      {props.showProxyUrlWarning && (
        <Alert variant="warning" className="mb-4">
          <AlertDescription>{t("mcpServers.catalogInstall.proxyUrlWarning")}</AlertDescription>
        </Alert>
      )}
      {ready.length > 0 && (
        <Section
          title={t("mcpServers.catalog.ready")}
          description={t("mcpServers.catalog.readyDescription")}
          options={install.accessPicker}
        >
          {grouped(ready, (server) => row(server))}
        </Section>
      )}
      {needsSetup.length > 0 && (
        <Section
          title={t("mcpServers.catalog.needsSetup")}
          description={t("mcpServers.catalog.needsSetupDescription")}
          options={ready.length === 0 && needsSetup.some(isDone) ? install.accessPicker : undefined}
        >
          {grouped(needsSetup, (server) => row(server, needOf(server)))}
        </Section>
      )}
    </>
  );
};
