"use client";

import type { ColumnDef, PaginationState } from "@tanstack/react-table";
import type { TFunction } from "i18next";
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { useKeys } from "@/app/(dashboard)/hooks/keys/useKeys";
import { useTeams, useTeamsTable } from "@/app/(dashboard)/hooks/teams/useTeams";
import type { KeyResponse, Team } from "@/components/key_team_helpers/key_list";
import { DataTable } from "@/components/shared/DataTable";
import { IdentityCell, StatusBadge, UserPopoverCell } from "@/components/shared/table_cells";
import { Badge } from "@/components/ui/badge";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { getKeyStatus } from "@/components/VirtualKeysPage/keyTableColumns";
import { keyDetailHref, teamDetailHref } from "@/utils/entityLinks";

export const ACCESS_GROUP_USAGE_TABS = ["teams", "keys"] as const;
export type AccessGroupUsageTab = (typeof ACCESS_GROUP_USAGE_TABS)[number];

const FIRST_PAGE: PaginationState = { pageIndex: 0, pageSize: 25 };

const teamColumns = (t: TFunction): ColumnDef<Team>[] => [
  {
    id: "team",
    header: t("modelsAndEndpoints.accessGroupUsageSheet.columns.team"),
    size: 320,
    cell: ({ row: { original: team } }) => (
      <IdentityCell
        title={team.team_alias || team.team_id}
        subtitle={team.team_alias ? team.team_id : undefined}
        href={teamDetailHref(team.team_id)}
      />
    ),
  },
];

const keyColumns = (t: TFunction, teamAliases: ReadonlyMap<string, string>): ColumnDef<KeyResponse>[] => [
  {
    id: "key",
    header: t("modelsAndEndpoints.accessGroupUsageSheet.columns.key"),
    size: 260,
    cell: ({ row: { original: key } }) => {
      const { tone, label, tooltip } = getKeyStatus(key, t);
      return (
        <IdentityCell
          title={key.key_alias || key.key_name || key.token}
          subtitle={key.key_alias ? key.key_name : undefined}
          badge={<StatusBadge tone={tone} label={label} tooltip={tooltip} />}
          href={keyDetailHref(key.token)}
        />
      );
    },
  },
  {
    id: "team",
    header: t("modelsAndEndpoints.accessGroupUsageSheet.columns.team"),
    size: 170,
    cell: ({ row: { original: key } }) =>
      key.team_id ? (
        <IdentityCell title={teamAliases.get(key.team_id) || key.team_id} href={teamDetailHref(key.team_id)} />
      ) : (
        "-"
      ),
  },
  {
    id: "owner",
    header: t("modelsAndEndpoints.accessGroupUsageSheet.columns.owner"),
    size: 170,
    cell: ({ row: { original: key } }) => (
      <UserPopoverCell
        userAlias={key.user?.user_alias ?? null}
        userEmail={key.user?.user_email ?? null}
        userId={key.user_id}
        width={170}
      />
    ),
  },
];

function TabLabel({ label, count }: { readonly label: string; readonly count: number | undefined }) {
  return (
    <>
      {label} {count !== undefined && <Badge variant="secondary">{count}</Badge>}
    </>
  );
}

interface AccessGroupUsageProps {
  readonly accessGroup: string;
  readonly tab: AccessGroupUsageTab;
  readonly onTabChange: (tab: AccessGroupUsageTab) => void;
}

function AccessGroupUsage({ accessGroup, tab, onTabChange }: AccessGroupUsageProps) {
  const { t } = useTranslation();
  const [teamPage, setTeamPage] = useState(FIRST_PAGE);
  const [keyPage, setKeyPage] = useState(FIRST_PAGE);
  const teamQuery = { accessGroup, sortBy: "team_alias", sortOrder: "asc" };
  const keyQuery = { accessGroup, sortBy: "key_alias", sortOrder: "asc", expand: "user" };
  const teams = useTeamsTable(teamPage.pageIndex + 1, teamPage.pageSize, teamQuery);
  const keys = useKeys(keyPage.pageIndex + 1, keyPage.pageSize, keyQuery);
  const teamList = teams.isError ? undefined : teams.data;
  const keyList = keys.isError ? undefined : keys.data;
  const { data: allTeams } = useTeams({ enabled: false });

  const columnsForTeams = useMemo(() => teamColumns(t), [t]);
  const columnsForKeys = useMemo(
    () => keyColumns(t, new Map(allTeams?.map((team) => [team.team_id, team.team_alias]))),
    [t, allTeams],
  );

  return (
    <>
      <SheetHeader className="border-b pr-12">
        <SheetTitle className="break-words">
          {t("modelsAndEndpoints.accessGroupUsageSheet.title", { accessGroup })}
        </SheetTitle>
        <SheetDescription>{t("modelsAndEndpoints.accessGroupUsageSheet.description")}</SheetDescription>
      </SheetHeader>
      <Tabs value={tab} onValueChange={onTabChange} className="min-h-0 flex-1 px-4 pb-4">
        <TabsList>
          <TabsTrigger value="teams">
            <TabLabel label={t("modelsAndEndpoints.accessGroupUsageSheet.tabs.teams")} count={teamList?.total} />
          </TabsTrigger>
          <TabsTrigger value="keys">
            <TabLabel label={t("modelsAndEndpoints.accessGroupUsageSheet.tabs.keys")} count={keyList?.total_count} />
          </TabsTrigger>
        </TabsList>
        <TabsContent value="teams" className="overflow-y-auto">
          <DataTable
            data={teamList?.teams ?? []}
            columns={columnsForTeams}
            getRowId={(team) => team.team_id}
            isLoading={teams.isPending || teams.isPlaceholderData}
            isError={teams.isError}
            errorMessage={t("modelsAndEndpoints.accessGroupUsageSheet.error.teams")}
            onRetry={() => void teams.refetch()}
            noDataMessage={t("modelsAndEndpoints.accessGroupUsageSheet.empty.teams")}
            paginationMode="server"
            pagination={teamPage}
            onPaginationChange={setTeamPage}
            rowCount={teamList?.total ?? 0}
            enableColumnResizing
            size="compact"
          />
        </TabsContent>
        <TabsContent value="keys" className="overflow-y-auto">
          <DataTable
            data={keyList?.keys ?? []}
            columns={columnsForKeys}
            getRowId={(key) => key.token}
            isLoading={keys.isPending || keys.isPlaceholderData}
            isError={keys.isError}
            errorMessage={t("modelsAndEndpoints.accessGroupUsageSheet.error.keys")}
            onRetry={() => void keys.refetch()}
            noDataMessage={t("modelsAndEndpoints.accessGroupUsageSheet.empty.keys")}
            paginationMode="server"
            pagination={keyPage}
            onPaginationChange={setKeyPage}
            rowCount={keyList?.total_count ?? 0}
            enableColumnResizing
            size="compact"
          />
        </TabsContent>
      </Tabs>
    </>
  );
}

interface AccessGroupUsageSheetProps extends Omit<AccessGroupUsageProps, "accessGroup"> {
  readonly accessGroup: string | null;
  readonly onClose: () => void;
}

export default function AccessGroupUsageSheet({ accessGroup, tab, onTabChange, onClose }: AccessGroupUsageSheetProps) {
  return (
    <Sheet open={Boolean(accessGroup)} onOpenChange={(open) => !open && onClose()}>
      <SheetContent className="data-[side=right]:w-full data-[side=right]:sm:max-w-2xl">
        {accessGroup && (
          <AccessGroupUsage key={accessGroup} accessGroup={accessGroup} tab={tab} onTabChange={onTabChange} />
        )}
      </SheetContent>
    </Sheet>
  );
}
