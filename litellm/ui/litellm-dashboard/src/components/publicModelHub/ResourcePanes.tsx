"use client";

import type { UseQueryResult } from "@tanstack/react-query";
import type { ColumnDef } from "@tanstack/react-table";
import { Bot, Puzzle, Server } from "lucide-react";
import * as React from "react";
import { useTranslation } from "react-i18next";

import type { Plugin } from "@/components/claude_code_plugins/types";
import { DataTable, DataTableSortHeader, useUrlTableState, type UrlTableState } from "@/components/shared/DataTable";
import {
  getAgentMetadataColumns,
  getMcpMetadataColumns,
  type AgentCard,
  type MCPServerData,
} from "@/components/PublicModelHubTableColumns";
import { matchesSearchTerm } from "@/utils/searchUtils";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { SkillFilters } from "@/components/claude_code_plugins/SkillFilters";
import { getSkillMetadataColumns } from "@/components/claude_code_plugins/SkillMetadataColumns";
import { useSkillFilters, matchesSkillFilters, skillTags } from "@/components/claude_code_plugins/skillCatalog";

import { CatalogDetails } from "./CatalogDetails";
import { CatalogFilters } from "./CatalogFilters";
import { LoadFailed, NoResults, NotListed } from "./HubEmpty";
import { SearchInput } from "./HubParts";
import { AgentInspector, McpInspector, serverDescription } from "./ResourceInspectors";
import { SkillInspector } from "./SkillInspector";
import { useOpenHref } from "./useHubUrlState";

interface PaneProps<T> {
  query: UseQueryResult<T[]>;
  selected: string | null;
  onSelect: (key: string | null) => void;
}

interface ResourcePaneProps<T> extends PaneProps<T> {
  table: UrlTableState;
  noun: string;
  icon: React.ReactNode;
  heading: string;
  loadingMessage: string;
  countMessage: (count: number) => string;
  filterLabel: string;
  allLabel: string;
  optionsFor: (row: T) => string[];
  matches: (row: T) => boolean;
  description: (row: T) => string | undefined | null;
  metadata: ColumnDef<T>[];
  renderDetail: (row: T) => React.ReactNode;
  extraFilters?: {
    active: boolean;
    clear: () => void;
    render: (active: boolean, clear: () => void) => React.ReactNode;
  };
}

function ResourceLink({
  name,
  description,
  domain,
  selected,
  onSelect,
}: {
  name: string;
  description?: string | null;
  domain?: string | null;
  selected: string | null;
  onSelect: (key: string) => void;
}) {
  const hrefFor = useOpenHref();
  const follow = (event: React.MouseEvent<HTMLAnchorElement>) => {
    if (event.button !== 0 || event.defaultPrevented) return;
    if (event.metaKey || event.ctrlKey) return;
    if (event.shiftKey || event.altKey) return;
    event.preventDefault();
    onSelect(name);
  };
  return (
    <a
      href={hrefFor(name)}
      aria-current={selected === name ? "true" : undefined}
      className="flex min-w-0 flex-col gap-1 rounded-sm py-2 outline-none hover:text-primary focus-visible:ring-2 focus-visible:ring-ring"
      onClick={follow}
    >
      <span className="font-mono text-sm font-medium whitespace-normal wrap-anywhere">{name}</span>
      {description && (
        <span className="line-clamp-2 text-xs whitespace-normal text-muted-foreground">{description}</span>
      )}
      {domain && <span className="text-xs whitespace-normal text-muted-foreground">{domain}</span>}
    </a>
  );
}

function filterOptions<T>(rows: T[], optionsFor: (row: T) => string[]) {
  const counts = new Map<string, number>();
  for (const row of rows) {
    for (const option of new Set(optionsFor(row))) counts.set(option, (counts.get(option) ?? 0) + 1);
  }
  return Array.from(counts.entries()).sort(([a], [b]) => a.localeCompare(b));
}

function responsiveMetadata<T>(columns: ColumnDef<T>[], mobileColumn: string) {
  return columns.map((column) =>
    column.id === mobileColumn
      ? column
      : {
          ...column,
          meta: { ...column.meta, className: "hidden sm:table-cell" },
        },
  );
}

function ResourcePane<T extends { name: string; domain?: string | null }>({
  query,
  selected,
  onSelect,
  table,
  noun,
  icon,
  heading,
  loadingMessage,
  countMessage,
  filterLabel,
  allLabel,
  optionsFor,
  matches,
  description,
  metadata,
  renderDetail,
  extraFilters,
}: ResourcePaneProps<T>) {
  const { t } = useTranslation();
  const { data, isPending: loading, isError: error, refetch } = query;
  const onRetry = () => void refetch();
  const [chosen, setChosen] = React.useState<string[]>([]);
  const rows = React.useMemo(() => [...(data ?? [])].sort((a, b) => a.name.localeCompare(b.name)), [data]);
  const options = React.useMemo(() => filterOptions(rows, optionsFor), [rows, optionsFor]);
  const shown = rows.filter(
    (row) => matches(row) && (chosen.length === 0 || optionsFor(row).some((option) => chosen.includes(option))),
  );
  const opened = rows.find((row) => row.name === selected);
  const missingName = opened === undefined && !loading ? selected : null;
  const showRefreshError = error && shown.length > 0;
  const filtered = Boolean((extraFilters?.active ?? table.search.trim()) || chosen.length);
  const clear = () => {
    if (extraFilters) extraFilters.clear();
    else table.setSearch("");
    setChosen([]);
  };
  const columns: ColumnDef<T>[] = [
    {
      accessorKey: "name",
      header: ({ column }) => <DataTableSortHeader column={column} title={heading} />,
      meta: { skeleton: "twoLine", className: "min-w-48 whitespace-normal" },
      cell: ({ row }) => (
        <ResourceLink
          name={row.original.name}
          description={description(row.original)}
          domain={row.original.domain}
          selected={selected}
          onSelect={onSelect}
        />
      ),
    },
    ...metadata,
  ];
  return (
    <div
      data-slot="catalog-layout"
      className="grid min-w-0 grid-cols-[220px_minmax(0,1fr)] gap-8 catalog-narrow:grid-cols-1"
    >
      <CatalogFilters count={chosen.length} onClear={() => setChosen([])}>
        <fieldset data-slot="catalog-filter-section" className="min-w-0">
          <legend className="mb-3 text-sm font-medium">{filterLabel}</legend>
          <div className="flex flex-col gap-3">
            <Button
              variant="ghost"
              size="sm"
              className="w-full justify-between"
              aria-pressed={chosen.length === 0}
              onClick={() => setChosen([])}
            >
              {allLabel}
              <span className="text-xs text-muted-foreground tabular-nums">{loading ? "-" : rows.length}</span>
            </Button>
            {options.map(([option, count]) => (
              <label key={option} className="flex cursor-pointer items-center gap-2.5 text-sm">
                <Checkbox
                  checked={chosen.includes(option)}
                  onCheckedChange={(checked) =>
                    setChosen((current) =>
                      checked ? [...current, option] : current.filter((value) => value !== option),
                    )
                  }
                />
                <span className="min-w-0 flex-1 wrap-anywhere">{option}</span>
                <span aria-hidden="true" className="text-xs text-muted-foreground tabular-nums">
                  {count}
                </span>
              </label>
            ))}
          </div>
        </fieldset>
      </CatalogFilters>
      <div data-slot="catalog-results" className="flex min-w-0 flex-col gap-4">
        <div data-slot="catalog-toolbar" className="flex flex-wrap items-center gap-3">
          {extraFilters ? (
            extraFilters.render(filtered, clear)
          ) : (
            <SearchInput
              value={table.search}
              onChange={table.setSearch}
              placeholder={t("publicModelHub.resourcePane.search", { noun })}
            />
          )}
        </div>
        <div data-slot="catalog-count" className="text-sm text-muted-foreground tabular-nums" aria-live="polite">
          {loading ? loadingMessage : !error && countMessage(shown.length)}
        </div>
        {showRefreshError && <LoadFailed noun={noun} onRetry={onRetry} />}
        <div data-slot="catalog-table" aria-busy={loading}>
          <DataTable
            data={shown}
            sortingMode="client"
            sorting={table.sorting}
            onSortingChange={table.onSortingChange}
            columns={columns}
            getRowId={(row) => row.name}
            isLoading={loading}
            loadingMessage={loadingMessage}
            isError={error}
            errorMessage={t("publicModelHub.loadFailed.title", { noun })}
            onRetry={onRetry}
            rowClassName={(row) => (row.original.name === selected ? "bg-muted/50" : "")}
            noDataMessage={
              <NoResults icon={icon} noun={noun} query={table.search} onClear={filtered ? clear : undefined} />
            }
          />
        </div>
      </div>
      <CatalogDetails name={selected} loading={loading && opened === undefined} onClose={() => onSelect(null)}>
        {opened && renderDetail(opened)}
        {missingName !== null && !error && <NotListed name={missingName} />}
        {missingName !== null && error && <LoadFailed noun={noun} onRetry={onRetry} />}
      </CatalogDetails>
    </div>
  );
}

const skillDomains = (skill: Plugin) => (skill.domain ? [skill.domain] : []);
const serverTransports = (server: MCPServerData) => [server.transport];

export function SkillsPane(props: PaneProps<Plugin>) {
  const { t } = useTranslation();
  const filters = useSkillFilters();
  return (
    <ResourcePane
      {...props}
      table={filters}
      extraFilters={{
        active: filters.active,
        clear: filters.clear,
        render: (active, clear) => (
          <SkillFilters {...filters} tags={skillTags(props.query.data ?? [])} active={active} clear={clear} />
        ),
      }}
      noun={t("publicModelHub.skillsPane.noun")}
      icon={<Puzzle />}
      heading={t("publicModelHub.catalog.skill")}
      loadingMessage={t("publicModelHub.catalog.loadingSkills")}
      countMessage={(count) => t("publicModelHub.catalog.skillCount", { count })}
      filterLabel={t("publicModelHub.catalog.domain")}
      allLabel={t("publicModelHub.catalog.allDomains")}
      optionsFor={skillDomains}
      matches={(skill) => matchesSkillFilters(skill, filters)}
      description={(skill) => skill.description}
      metadata={getSkillMetadataColumns<Plugin>()}
      renderDetail={(skill) => <SkillInspector skill={skill} />}
    />
  );
}

const tableDefaults = { defaultPageSize: 50, defaultSort: { id: "name", desc: false }, filterColumns: [] } as const;

const agentTags = (agent: AgentCard) => (agent.skills ?? []).flatMap((skill) => skill.tags ?? []);

export function AgentsPane(props: PaneProps<AgentCard>) {
  const { t } = useTranslation();
  const table = useUrlTableState({ ...tableDefaults, keyPrefix: "agents_", sortFields: ["name", "version"] });
  const metadata = responsiveMetadata(getAgentMetadataColumns(), "version");
  return (
    <ResourcePane
      {...props}
      table={table}
      noun={t("publicModelHub.agentsPane.noun")}
      icon={<Bot />}
      heading={t("aiHub.publicModelHubColumns.agents.name")}
      loadingMessage={t("aiHub.publicModelHub.agents.loading")}
      countMessage={(count) => t("publicModelHub.catalog.agentCount", { count })}
      filterLabel={t("publicModelHub.agentsPane.filterLabel")}
      allLabel={t("publicModelHub.catalog.allSkillTags")}
      optionsFor={agentTags}
      matches={(agent) =>
        matchesSearchTerm(table.search, [
          agent.name,
          agent.description,
          agent.provider?.organization,
          ...(agent.skills ?? []).map((skill) => skill.name),
          ...agentTags(agent),
        ])
      }
      description={(agent) => agent.description}
      metadata={metadata}
      renderDetail={(agent) => <AgentInspector agent={agent} />}
    />
  );
}

export function McpPane(props: PaneProps<MCPServerData>) {
  const { t } = useTranslation();
  const metadata = responsiveMetadata(getMcpMetadataColumns(), "transport");
  const table = useUrlTableState({
    ...tableDefaults,
    keyPrefix: "mcp_",
    sortFields: ["name", "transport", "auth_type"],
  });
  return (
    <ResourcePane
      {...props}
      table={table}
      noun={t("publicModelHub.mcpPane.noun")}
      icon={<Server />}
      heading={t("aiHub.publicModelHubColumns.mcp.serverName")}
      loadingMessage={t("aiHub.publicModelHub.mcp.loading")}
      countMessage={(count) => t("publicModelHub.catalog.serverCount", { count })}
      filterLabel={t("publicModelHub.mcpPane.filterLabel")}
      allLabel={t("publicModelHub.catalog.allTransports")}
      optionsFor={serverTransports}
      matches={(server) =>
        matchesSearchTerm(table.search, [
          server.name,
          server.server_name,
          server.alias,
          serverDescription(server),
          server.transport,
        ])
      }
      description={serverDescription}
      metadata={metadata}
      renderDetail={(server) => <McpInspector server={server} />}
    />
  );
}
