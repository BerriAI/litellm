"use client";

import { useQuery, type QueryStatus } from "@tanstack/react-query";
import { ExternalLink, FileCode2 } from "lucide-react";
import { useQueryState, parseAsString, parseAsStringLiteral } from "nuqs";
import { useTranslation } from "react-i18next";

import { useAllTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { getGatewayBaseUrl } from "@/components/networking";
import CopyButton from "@/components/shared/CopyButton";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { SearchSelect } from "@/components/shared/SearchSelect";
import { Page, PageTabs, PageTabsList, PageTabsTrigger, PageTabsContent } from "@/components/shared/Page";
import { productNames } from "@/i18n/untranslated/productNames";
import { isProxyAdminRole } from "@/utils/roles";
import {
  catalogFilename,
  clients,
  type Client,
  configurationFile,
  listClientModels,
  setupGuide,
  verifiedPersonalModels,
} from "./clientFiles";

function modelsStatus(teams: QueryStatus, hasScope: boolean, models: QueryStatus, model?: string) {
  if (teams === "error") return "teamsError";
  if (teams === "success" && !hasScope) return "noScope";
  if (models === "error") return "error";
  if (models === "pending") return "loading";
  return model ? null : "empty";
}

function scopeOptions(teams: ReturnType<typeof useAllTeams>["data"], individual: boolean, label: string) {
  return [
    ...(teams ?? [])
      .filter((team) => !team.blocked)
      .map((team) => ({
        value: `team:${team.team_id}`,
        teamId: team.team_id,
        label: team.team_alias || team.team_id,
        sublabel: team.team_alias ? team.team_id : undefined,
      })),
    ...(individual ? [{ value: "individual", teamId: undefined, label }] : []),
  ];
}

function usePersonalScope(
  auth: ReturnType<typeof useAuthorized>,
  teams: ReturnType<typeof useAllTeams>,
  canList: boolean,
  label: string,
) {
  const { accessToken, userId } = auth;
  const gateway = getGatewayBaseUrl();
  const admin = !auth.isViewOnly && isProxyAdminRole(auth.userRole);
  const allowPersonal = !admin && !auth.disabledPersonalKeyCreation && !auth.isViewOnly;
  const verifyPersonal = canList && allowPersonal && !!teams.data?.length;
  const options = {
    queryKey: ["client-configuration-personal", gateway, accessToken, userId, teams.dataUpdatedAt],
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      verifiedPersonalModels(accessToken!, userId!, teams.data!, signal),
    enabled: verifyPersonal,
    retry: false,
  };
  const personal = useQuery(options);
  const verified = verifyPersonal && personal.isSuccess ? personal.data : null;
  const scopes = scopeOptions(teams.data, admin || !!verified, label);
  const verifying = verifyPersonal && personal.isPending;
  const showUnavailable = canList && teams.isSuccess && !(admin || verified || verifying);
  const reason =
    auth.disabledPersonalKeyCreation || auth.isViewOnly
      ? "clientConfiguration.personalDisabled"
      : "clientConfiguration.personalUnverified";
  const unavailable = showUnavailable ? reason : null;
  return { scopes, verified, verifying, unavailable } as const;
}
const clientParam = parseAsStringLiteral(clients).withDefault("codex");

function useClientConfiguration(client: Client, selectedScope: string | null, selectedModel: string | null) {
  const { t } = useTranslation();
  const auth = useAuthorized();
  const { accessToken, userId, isAuthorized } = auth;
  const teams = useAllTeams();
  const gateway = getGatewayBaseUrl();
  const canList = Boolean(isAuthorized && userId && accessToken);
  const { scopes, verified, verifying, unavailable } = usePersonalScope(
    auth,
    teams,
    canList,
    t("clientConfiguration.individual"),
  );
  const scope =
    scopes.find((item) => item.value === selectedScope) ??
    (selectedScope === "individual" && verifying ? undefined : scopes[0]);
  const personalGrants = scope?.value === "individual" && verified ? verified : undefined;
  const hasScope = Boolean(teams.isSuccess && scope);
  const models = useQuery({
    queryKey: ["client-configuration", gateway, accessToken, client, scope?.value, personalGrants],
    queryFn: ({ signal }) =>
      listClientModels(client, accessToken!, { teamId: scope?.teamId, personal: personalGrants }, signal),
    enabled: canList && hasScope,
  });
  const { names = [], catalog } = models.data ?? {};
  const model = names.find((name) => name === selectedModel) ?? names[0];
  const status = modelsStatus(
    !hasScope && verifying ? "pending" : teams.status,
    hasScope,
    canList ? models.status : "pending",
    model,
  );
  const file =
    status === null
      ? configurationFile(client, new URL(gateway, window.location.origin).href, model, personalGrants && names)
      : null;
  return {
    scope,
    scopes,
    unavailable,
    hasScope,
    names,
    model,
    status,
    file,
    catalog,
    personalGrants,
  } as const;
}

export default function ClientConfigurationPage() {
  const { t } = useTranslation();
  const [client, setClient] = useQueryState("client", clientParam);
  const [selectedScope, setScope] = useQueryState("scope", parseAsString);
  const [selectedModel, setModel] = useQueryState("model", parseAsString);
  const { scope, scopes, unavailable, hasScope, names, model, status, file, catalog, personalGrants } =
    useClientConfiguration(client, selectedScope, selectedModel);
  return (
    <Page className="mx-auto max-w-5xl">
      <PageHeader>
        <PageHeaderTitle>{t("shell.nav.items.clientConfiguration")}</PageHeaderTitle>
        <PageHeaderDescription>{t("clientConfiguration.description")}</PageHeaderDescription>
      </PageHeader>
      <div className="space-y-2">
        <label htmlFor="config-scope" className="text-sm font-medium">
          {t("clientConfiguration.scope")}
        </label>
        <SearchSelect
          inputId="config-scope"
          value={scope?.value}
          options={scopes}
          onValueChange={setScope}
          allowClear={false}
          disabled={!hasScope}
          className="max-w-sm"
        />
        {unavailable && <p className="text-sm text-muted-foreground">{t(unavailable)}</p>}
      </div>
      <PageTabs
        value={client}
        onValueChange={(value) => {
          void setClient(clientParam.parse(String(value)));
        }}
      >
        <PageTabsList aria-label={t("clientConfiguration.client")}>
          {clients.map((item) => (
            <PageTabsTrigger key={item} value={item}>
              {productNames[item]}
            </PageTabsTrigger>
          ))}
        </PageTabsList>
        <PageTabsContent value={client}>
          <section className="space-y-3">
            <h2 className="text-base font-semibold">
              {t(client === "claudeDesktop" ? "clientConfiguration.gatewayModels" : "clientConfiguration.models")}
            </h2>
            {status ? (
              <p role="status" className="text-sm text-muted-foreground">
                {t(`clientConfiguration.${status}`)}
              </p>
            ) : (
              <ul className="flex max-h-52 flex-wrap gap-2 overflow-auto">
                {names.map((name) => (
                  <li key={name}>
                    {client === "claudeDesktop" ? (
                      <code className="text-sm">{name}</code>
                    ) : (
                      <button
                        type="button"
                        aria-pressed={name === model}
                        onClick={() => void setModel(name)}
                        className="rounded-md border px-2.5 py-1 font-mono text-xs hover:bg-muted aria-pressed:border-primary aria-pressed:bg-muted"
                      >
                        {name}
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </section>
          {file && (
            <section className="space-y-3 rounded-lg border p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-base font-semibold">{t("clientConfiguration.files")}</h2>
                <a
                  href={`https://docs.litellm.ai/docs/proxy/client_setup/${setupGuide[client]}`}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-sm text-muted-foreground underline hover:text-foreground"
                >
                  {t("clientConfiguration.guide")}
                  <ExternalLink size={13} />
                </a>
              </div>
              <p className="text-sm text-muted-foreground">{t(`clientConfiguration.${client}`)}</p>
              <div className="flex items-center gap-2">
                <FileCode2 size={16} />
                <code className="flex-1 text-sm">{file.name}</code>
                <CopyButton key={file.text} variant="action" label={t("clientConfiguration.copy")} value={file.text} />
              </div>
              <pre className="overflow-auto rounded-md bg-muted p-4 text-xs">
                <code>{file.text}</code>
              </pre>
              {catalog && (
                <div className="space-y-2 border-t pt-3">
                  <div className="flex items-center gap-2">
                    <FileCode2 size={16} />
                    <code className="flex-1 text-sm">{catalogFilename}</code>
                    <CopyButton
                      key={scope?.value}
                      variant="action"
                      label={t("clientConfiguration.catalog")}
                      value={catalog}
                    />
                  </div>
                  <p className="text-sm text-muted-foreground">
                    {t(personalGrants ? "clientConfiguration.personalCatalogHint" : "clientConfiguration.catalogHint")}
                  </p>
                </div>
              )}
            </section>
          )}
        </PageTabsContent>
      </PageTabs>
    </Page>
  );
}
