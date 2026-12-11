"use client";

import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { parseAsBoolean, parseAsString, useQueryStates } from "nuqs";
import { useTranslation } from "react-i18next";
import {
  createMCPAccessRequest,
  fetchMCPCatalog,
  teamListCall,
  type MCPCatalogResponse,
} from "@/components/networking";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { toast } from "@/lib/toast";
import { isUserTeamAdminForSingleTeam } from "@/utils/roles";
import { MCPAccessNotesDialog } from "./MCPAccessNotesDialog";
import { mcpAccessQueryKey } from "./mcpAccessQueryKeys";

const filters = {
  catalog_team: parseAsString,
  catalog_search: parseAsString.withDefault(""),
  catalog_ungranted: parseAsBoolean.withDefault(false),
};

type Server = MCPCatalogResponse["servers"][number];
type RequestTarget = { server: Server; teamId?: string; personal: boolean; teams: ScopeTeam[] };
type ScopeTeam = {
  team_id: string;
  team_alias?: string | null;
  admins?: string[] | null;
  members_with_roles?: Parameters<typeof isUserTeamAdminForSingleTeam>[0];
};

const STATUS_LABELS = {
  granted: "mcpServers.selfServe.granted",
  pending: "mcpServers.selfServe.pendingApproval",
  not_granted: "mcpServers.selfServe.notGranted",
} as const;

function CatalogCard({ server, onRequest }: { server: Server; onRequest?: () => void }) {
  const { t } = useTranslation();
  return (
    <article className="flex min-w-0 flex-col items-start gap-3 rounded-lg border bg-card p-4">
      <div className="flex w-full flex-wrap items-start justify-between gap-2">
        <h3 className="min-w-0 break-words font-semibold">{server.server_name}</h3>
        <Badge variant={server.access_status === "granted" ? "default" : "secondary"}>
          {t(STATUS_LABELS[server.access_status])}
        </Badge>
      </div>
      {server.description && <p className="break-words text-sm text-muted-foreground">{server.description}</p>}
      <dl className="space-y-1 break-words text-sm">
        {server.alias && (
          <div>
            <dt className="inline font-medium">{t("mcpServers.selfServe.alias")}: </dt>
            <dd className="inline">{server.alias}</dd>
          </div>
        )}
        {server.owner && (
          <div>
            <dt className="inline font-medium">{t("mcpServers.selfServe.owner")}: </dt>
            <dd className="inline">{server.owner}</dd>
          </div>
        )}
        <div>
          <dt className="inline font-medium">{t("mcpServers.selfServe.transport")}: </dt>
          <dd className="inline">{server.transport}</dd>
        </div>
        <div>
          <dt className="inline font-medium">{t("mcpServers.selfServe.auth")}: </dt>
          <dd className="inline">{server.auth_type ?? t("mcpServers.selfServe.none")}</dd>
        </div>
      </dl>
      {server.tool_names.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {server.tool_names.slice(0, 6).map((tool) => (
            <Badge className="max-w-full whitespace-normal break-all" key={tool} variant="outline">
              {tool}
            </Badge>
          ))}
          {server.tool_names.length > 6 && (
            <Badge variant="outline">{t("mcpServers.selfServe.more", { count: server.tool_names.length - 6 })}</Badge>
          )}
        </div>
      )}
      {onRequest && (
        <Button className="mt-auto" onClick={onRequest}>
          {t("mcpServers.selfServe.requestAccess")}
        </Button>
      )}
    </article>
  );
}

export function MCPCatalogTab({
  accessToken,
  userId,
  isProxyAdmin,
}: {
  accessToken: string;
  userId: string;
  isProxyAdmin: boolean;
}) {
  const { t } = useTranslation();
  const [{ catalog_team, catalog_search, catalog_ungranted }, setFilters] = useQueryStates(filters);
  const [target, setTarget] = useState<RequestTarget | null>(null);
  const queryClient = useQueryClient();
  const accessKey = mcpAccessQueryKey(accessToken);
  const teams = useQuery({
    queryKey: ["mcp-catalog-teams", accessToken, userId, isProxyAdmin],
    queryFn: (): Promise<ScopeTeam[]> => teamListCall(accessToken, null, isProxyAdmin ? null : userId),
  });
  const visibleTeams = teams.data ?? [];
  const eligibleTeams = visibleTeams.filter(
    (team) =>
      isProxyAdmin ||
      team.admins?.includes(userId) ||
      isUserTeamAdminForSingleTeam(team.members_with_roles ?? null, userId),
  );
  const teamFilter = visibleTeams.find((team) => team.team_id === catalog_team)?.team_id;
  const defaultRequestTeam = eligibleTeams.find((team) => team.team_id === teamFilter)?.team_id;
  const catalog = useQuery({
    queryKey: [...accessKey, "catalog", teamFilter, catalog_search, catalog_ungranted],
    queryFn: () =>
      fetchMCPCatalog(accessToken, {
        ...(teamFilter ? { team_id: teamFilter } : {}),
        search: catalog_search.trim() || undefined,
        only_ungranted: catalog_ungranted,
      }),
    enabled: catalog_team === null || !teams.isPending,
  });
  const request = useMutation({
    mutationFn: ({ selected, reason }: { selected: RequestTarget; reason?: string }) =>
      createMCPAccessRequest(accessToken, {
        server_id: selected.server.server_id,
        team_id: selected.teamId,
        reason,
      }),
    onSuccess: async () => {
      setTarget(null);
      toast.success(t("mcpServers.selfServe.requestSuccess"));
      await queryClient.invalidateQueries({ queryKey: accessKey });
    },
    onError: (error) => toast.error(error.message || t("mcpServers.selfServe.saveError")),
  });
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-4">
        <label className="grid gap-1.5 text-sm font-medium">
          {t("mcpServers.selfServe.filterByTeam")}
          <select
            className="h-9 rounded-md border bg-background px-3 text-sm"
            value={teamFilter ?? ""}
            onChange={(event) => void setFilters({ catalog_team: event.target.value || null })}
          >
            <option value="">{t("mcpServers.selfServe.allAccess")}</option>
            {visibleTeams.map((team) => (
              <option key={team.team_id} value={team.team_id}>
                {team.team_alias || team.team_id}
              </option>
            ))}
          </select>
        </label>
        <label className="grid gap-1.5 text-sm font-medium">
          {t("mcpServers.selfServe.searchCatalog")}
          <Input
            type="search"
            value={catalog_search}
            maxLength={256}
            onChange={(event) => void setFilters({ catalog_search: event.target.value })}
          />
        </label>
        <label className="flex h-9 items-center gap-2 text-sm">
          <Switch
            checked={catalog_ungranted}
            onCheckedChange={(checked) => void setFilters({ catalog_ungranted: checked })}
          />
          {t("mcpServers.selfServe.onlyUngranted")}
        </label>
      </div>
      {teams.isError && (
        <p role="alert" className="text-sm text-destructive">
          {t("mcpServers.selfServe.teamError")}
        </p>
      )}
      {catalog.isPending && (
        <p role="status" className="text-sm text-muted-foreground">
          {t("mcpServers.selfServe.loading")}
        </p>
      )}
      {catalog.isError && (
        <p role="alert" className="text-sm text-destructive">
          {t("mcpServers.selfServe.loadError")}
        </p>
      )}
      {catalog.data?.servers.length === 0 && (
        <p className="text-sm text-muted-foreground">{t("mcpServers.selfServe.emptyCatalog")}</p>
      )}
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {catalog.data?.servers.map((server) => {
          const personal = !server.personal_request_pending;
          const requestableTeams = eligibleTeams.filter(
            (team) => !server.pending_request_team_ids?.includes(team.team_id),
          );
          const alternateTarget = !teamFilter && (personal || requestableTeams.length > 0);
          const canRequest =
            server.access_status === "not_granted" || (server.access_status === "pending" && alternateTarget);
          const teamId = defaultRequestTeam ?? (personal ? undefined : requestableTeams[0]?.team_id);
          const nextTarget: RequestTarget = { server, teamId, personal, teams: requestableTeams };
          return (
            <CatalogCard
              key={server.server_id}
              server={server}
              onRequest={canRequest ? () => setTarget(nextTarget) : undefined}
            />
          );
        })}
      </div>
      {target && (
        <MCPAccessNotesDialog
          title={t("mcpServers.selfServe.requestAccess")}
          description={t("mcpServers.selfServe.requestFor", {
            server: target.server.server_name,
          })}
          notesLabel={t("mcpServers.selfServe.reason")}
          submitLabel={t("mcpServers.selfServe.send")}
          saving={request.isPending}
          onClose={() => setTarget(null)}
          onSubmit={(reason) => request.mutate({ selected: target, reason })}
        >
          {target.teams.length > 0 && (
            <label className="grid gap-1.5 text-sm font-medium">
              {t("mcpServers.selfServe.requestTarget")}
              <select
                className="h-9 rounded-md border bg-background px-3 text-sm"
                value={target.teamId ?? ""}
                disabled={request.isPending}
                onChange={(event) => setTarget({ ...target, teamId: event.target.value || undefined })}
              >
                {target.personal && <option value="">{t("mcpServers.selfServe.myself")}</option>}
                {target.teams.map((team) => (
                  <option key={team.team_id} value={team.team_id}>
                    {team.team_alias || team.team_id}
                  </option>
                ))}
              </select>
            </label>
          )}
        </MCPAccessNotesDialog>
      )}
    </div>
  );
}
