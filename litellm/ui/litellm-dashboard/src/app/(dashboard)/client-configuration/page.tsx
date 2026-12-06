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
import { catalogFilename, clients, configurationFile, listClientModels, setupGuide } from "./clientFiles";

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
      })),
    ...(individual ? [{ value: "individual", teamId: undefined, label }] : []),
  ];
}

const clientParam = parseAsStringLiteral(clients).withDefault("codex");

export default function ClientConfigurationPage() {
  const { t } = useTranslation();
  const { accessToken, isAuthorized, userId, userRole, disabledPersonalKeyCreation } = useAuthorized();
  const teams = useAllTeams();
  const [client, setClient] = useQueryState("client", clientParam);
  const [selectedScope, setScope] = useQueryState("scope", parseAsString);
  const [selectedModel, setModel] = useQueryState("model", parseAsString);
  const scopes = scopeOptions(
    teams.data,
    !disabledPersonalKeyCreation || isProxyAdminRole(userRole),
    t("clientConfiguration.individual"),
  );
  const scope = scopes.find((item) => item.value === selectedScope) ?? scopes[0];
  const gateway = getGatewayBaseUrl();
  const canList = Boolean(isAuthorized && userId && accessToken);
  const hasScope = Boolean(teams.isSuccess && scope);
  const models = useQuery({
    queryKey: ["client-configuration", gateway, accessToken, client, scope?.value],
    queryFn: ({ signal }) => listClientModels(client, accessToken!, scope?.teamId, signal),
    enabled: canList && hasScope,
  });
  const names = models.data?.names ?? [];
  const model = names.find((name) => name === selectedModel) ?? names[0];
  const status = modelsStatus(teams.status, hasScope, canList ? models.status : "pending", model);
  const file = status === null ? configurationFile(client, new URL(gateway, window.location.origin).href, model) : null;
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
            <h2 className="text-base font-semibold">{t("clientConfiguration.models")}</h2>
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
              {models.data?.catalog && (
                <div className="space-y-2 border-t pt-3">
                  <div className="flex items-center gap-2">
                    <FileCode2 size={16} />
                    <code className="flex-1 text-sm">{catalogFilename}</code>
                    <CopyButton
                      key={scope?.value}
                      variant="action"
                      label={t("clientConfiguration.catalog")}
                      value={models.data.catalog}
                    />
                  </div>
                  <p className="text-sm text-muted-foreground">{t("clientConfiguration.catalogHint")}</p>
                </div>
              )}
            </section>
          )}
        </PageTabsContent>
      </PageTabs>
    </Page>
  );
}
