"use client";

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
import { Badges, SearchInput } from "./HubParts";
import { mcpAuthLabel } from "./hubFormat";
import { AgentInspector } from "./AgentInspector";
import { McpInspector, serverDescription } from "./McpInspector";
import { SkillInspector } from "./SkillInspector";
import { useOpenHref } from "./useHubUrlState";

interface PaneProps<T> {
  rows: T[] | undefined;
  loading: boolean;
  error: boolean;
  onRetry: () => void;
  selected: string | null;
  selectedId?: string | null;
  onSelect: (name: string | null, id?: string) => void;
}

interface ResourcePaneProps<T> extends PaneProps<T> {
  table: UrlTableState;
  idFor?: (row: T) => string;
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
  id,
  selected,
  onSelect,
}: {
  name: string;
  description?: string | null;
  domain?: string | null;
  id?: string;
  selected: boolean;
  onSelect: (name: string, id?: string) => void;
}) {
  const hrefFor = useOpenHref();
  const follow = (event: React.MouseEvent<HTMLAnchorElement>) => {
    if (event.button !== 0 || event.defaultPrevented) return;
    if (event.metaKey || event.ctrlKey) return;
    if (event.shiftKey || event.altKey) return;
    event.preventDefault();
    onSelect(name, id);
  };
  return (
    <a
      href={hrefFor(name, id)}
      aria-current={selected ? "true" : undefined}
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
  rows: data,
  loading,
  error,
  onRetry,
  idFor,
  selectedId,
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
  const [chosen, setChosen] = React.useState<string[]>([]);
  const rows = data ?? [];
  const options = React.useMemo(() => filterOptions(data ?? [], optionsFor), [data, optionsFor]);
  const shown = rows.filter(
    (row) => matches(row) && (chosen.length === 0 || optionsFor(row).some((option) => chosen.includes(option))),
  );
  const matchesSelection =
    selected === null
      ? []
      : rows.filter((row) => (selectedId && idFor ? idFor(row) === selectedId : row.name === selected));
  const opened = matchesSelection.length === 1 ? matchesSelection[0] : undefined;
  const details = () => {
    if (opened) return renderDetail(opened);
    if (selected === null || loading) return null;
    if (error) return <LoadFailed noun={noun} onRetry={onRetry} />;
    if (matchesSelection.length > 1) {
      return <p className="p-6 text-sm">{t("publicModelHub.resourcePane.ambiguous", { name: selected })}</p>;
    }
    return <NotListed name={selected} />;
  };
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
          id={idFor?.(row.original)}
          selected={row.original === opened}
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
            getRowId={idFor ?? ((row) => row.name)}
            isLoading={loading}
            loadingMessage={loadingMessage}
            isError={error}
            errorMessage={t("publicModelHub.loadFailed.title", { noun })}
            onRetry={onRetry}
            rowClassName={(row) => (row.original === opened ? "bg-muted/50" : "")}
            noDataMessage={
              <NoResults icon={icon} noun={noun} query={table.search} onClear={filtered ? clear : undefined} />
            }
          />
        </div>
      </div>
      <CatalogDetails name={selected} loading={loading && opened === undefined} onClose={() => onSelect(null)}>
        {details()}
      </CatalogDetails>
    </div>
  );
}

const skillDomains = (skill: Plugin) => (skill.domain ? [skill.domain] : []);
const serverTransports = (server: MCPServerData) => (server.transport ? [server.transport] : []);

export function SkillsPane(props: PaneProps<Plugin>) {
  const { t } = useTranslation();
  const filters = useSkillFilters();
  const skills = React.useMemo(
    () => [...(props.rows ?? [])].sort((a, b) => a.name.localeCompare(b.name)),
    [props.rows],
  );
  return (
    <ResourcePane
      {...props}
      rows={skills}
      table={filters}
      extraFilters={{
        active: filters.active,
        clear: filters.clear,
        render: (active, clear) => <SkillFilters {...filters} tags={skillTags(skills)} active={active} clear={clear} />,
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

const agentId = (agent: AgentCard) => agent.url.slice(agent.url.lastIndexOf("/") + 1);

export function AgentsPane(props: PaneProps<AgentCard>) {
  const { t } = useTranslation();
  const table = useUrlTableState({ ...tableDefaults, keyPrefix: "agents_", sortFields: ["name", "version"] });
  const rows = React.useMemo(
    () => props.rows?.map((agent) => (agent.name?.trim() ? agent : { ...agent, name: agentId(agent) })),
    [props.rows],
  );
  const metadata = responsiveMetadata<AgentCard>(
    [
      ...getAgentMetadataColumns(),
      {
        id: "tags",
        header: t("publicModelHub.agentsPane.filterLabel"),
        enableSorting: false,
        cell: ({ row }) => <Badges items={[...new Set(agentTags(row.original))]} />,
      },
    ],
    "version",
  );
  return (
    <ResourcePane
      {...props}
      rows={rows}
      idFor={agentId}
      table={table}
      noun={t("publicModelHub.agentsPane.noun")}
      icon={<Bot />}
      heading={t("publicModelHub.catalog.agent")}
      loadingMessage={t("publicModelHub.catalog.loading", { noun: t("publicModelHub.agentsPane.noun") })}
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
  const metadata = responsiveMetadata(getMcpMetadataColumns(mcpAuthLabel), "transport");
  const table = useUrlTableState({
    ...tableDefaults,
    keyPrefix: "mcp_",
    sortFields: ["name", "transport", "auth_type"],
  });
  return (
    <ResourcePane
      {...props}
      idFor={(server) => server.server_id}
      table={table}
      noun={t("publicModelHub.mcpPane.noun")}
      icon={<Server />}
      heading={t("publicModelHub.catalog.mcpServer")}
      loadingMessage={t("publicModelHub.catalog.loading", { noun: t("publicModelHub.mcpPane.noun") })}
      countMessage={(count) => t("publicModelHub.catalog.mcpServerCount", { count })}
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
