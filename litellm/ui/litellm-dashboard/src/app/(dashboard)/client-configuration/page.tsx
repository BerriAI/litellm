"use client";

import { useQuery, type QueryStatus } from "@tanstack/react-query";
import { useQueryState, parseAsString, parseAsStringLiteral } from "nuqs";
import { useTranslation } from "react-i18next";

import { useAllTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { getGatewayBaseUrl } from "@/components/networking";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { SearchSelect } from "@/components/shared/SearchSelect";
import { Page } from "@/components/shared/Page";
import { ClientSetup } from "./ClientSetup";
import { isProxyAdminRole } from "@/utils/roles";
import { clients, type Client, listClientModels, verifiedPersonalModels } from "./clientFiles";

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
  const verified = verifyPersonal && personal.isSuccess && !personal.isFetching ? personal.data : null;
  const scopes = scopeOptions(teams.data, admin || !!verified, label);
  const verifying = verifyPersonal && (personal.isPending || personal.isFetching);
  const showUnavailable = canList && teams.isSuccess && !(admin || verified || verifying);
  const reason =
    auth.disabledPersonalKeyCreation || auth.isViewOnly
      ? "clientConfiguration.personalDisabled"
      : "clientConfiguration.personalUnverified";
  const unavailable = showUnavailable ? reason : null;
  return { scopes, verified, verifying, unavailable } as const;
}
const modeParam = parseAsStringLiteral(["all", "selected"] as const).withDefault("all");
const clientParam = parseAsStringLiteral(clients).withDefault("codex");

function useClientConfiguration(client: Client, selectedScope: string | null) {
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
  const modelStatus = models.isFetching || !canList ? "pending" : models.status;
  const status = modelsStatus(
    !hasScope && verifying ? "pending" : teams.status,
    hasScope,
    modelStatus,
    models.data?.models[0]?.id,
  );
  const scopeKey = JSON.stringify([gateway, userId, scope?.value ?? selectedScope]);
  return {
    scope,
    scopes,
    unavailable,
    hasScope,
    status,
    scopeKey,
    data: models.data,
    personal: !!personalGrants,
  } as const;
}

export default function ClientConfigurationPage() {
  const { t } = useTranslation();
  const [mode, setMode] = useQueryState("mode", modeParam);
  const [client, setClient] = useQueryState("client", clientParam);
  const [selectedScope, setScope] = useQueryState("scope", parseAsString);
  const { scope, scopes, unavailable, hasScope, status, scopeKey, data, personal } = useClientConfiguration(
    client,
    selectedScope,
  );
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
      <ClientSetup
        mode={mode}
        onModeChange={setMode}
        key={scopeKey}
        client={client}
        onClientChange={setClient}
        data={data}
        status={status}
        personal={personal}
      />
    </Page>
  );
}
