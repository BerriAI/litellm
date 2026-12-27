"use client";

import type { UseQueryResult } from "@tanstack/react-query";
import type { ColumnDef } from "@tanstack/react-table";
import { Bot, Puzzle, Server } from "lucide-react";
import * as React from "react";
import { useTranslation } from "react-i18next";

import type { Plugin } from "@/components/claude_code_plugins/types";
import { DataTable, DataTableSortHeader, useUrlTableState, type UrlTableState } from "@/components/shared/DataTable";
import {
  getPublicAgentHubColumns,
  getPublicMCPHubColumns,
  type AgentCard,
  type MCPServerData,
} from "@/components/PublicModelHubTableColumns";
import { matchesSearchTerm } from "@/utils/searchUtils";
import { Button } from "@/components/ui/button";
import { SkillFilters } from "@/components/claude_code_plugins/SkillFilters";
import { getSkillMetadataColumns } from "@/components/claude_code_plugins/SkillMetadataColumns";
import { useSkillFilters, matchesSkillFilters, skillTags } from "@/components/claude_code_plugins/skillCatalog";

import { CatalogDetails } from "./CatalogDetails";
import { CatalogFilters } from "./CatalogFilters";
import { LoadFailed, NoResults, NotListed } from "./HubEmpty";
import { CatalogFilter } from "./ModelsPane";
import { SearchInput } from "./HubParts";
import { mcpAuthLabel } from "./hubFormat";
import { AgentInspector } from "./AgentInspector";
import { McpInspector } from "./McpInspector";
import { SkillInspector } from "./SkillInspector";
import { useOpenLink } from "./useHubUrlState";

interface PaneProps<T> {
  query: UseQueryResult<T[]>;
  selected: string | null;
  selectedId?: string | null;
  onSelect: (name: string | null, id?: string) => void;
}

interface Resource {
  name: string;
  description?: string | null;
  domain?: string | null;
  catalogId?: string;
}

function ResourceLink({
  item,
  selected,
  onSelect,
}: {
  item: Resource;
  selected: boolean;
  onSelect: PaneProps<Resource>["onSelect"];
}) {
  const link = useOpenLink(item.name, onSelect, item.catalogId);
  return (
    <a
      {...link}
      aria-current={selected ? "true" : undefined}
      className="flex min-w-0 flex-col gap-1 rounded-sm py-2 outline-none hover:text-primary focus-visible:ring-2 focus-visible:ring-ring"
    >
      <span className="font-mono text-sm font-medium whitespace-normal wrap-anywhere">{item.name}</span>
      {item.description && (
        <span className="line-clamp-2 text-xs whitespace-normal text-muted-foreground">{item.description}</span>
      )}
      {item.domain && <span className="text-xs whitespace-normal text-muted-foreground">{item.domain}</span>}
    </a>
  );
}

function filterOptions<T>(rows: T[], optionsFor: (row: T) => string[]) {
  const counts = new Map<string, number>();
  for (const row of rows) {
    for (const option of new Set(optionsFor(row))) counts.set(option, (counts.get(option) ?? 0) + 1);
  }
  return Array.from(counts, ([value, count]) => ({ value, label: value, count })).sort((a, b) =>
    a.label.localeCompare(b.label),
  );
}

const catalogs = {
  skills: { field: "skill", icon: Puzzle, all: "allDomains" },
  agents: { field: "agent", icon: Bot, all: "allSkillTags" },
  mcp: { field: "mcpServer", icon: Server, all: "allTransports" },
} as const;

interface ResourcePaneProps<T> extends PaneProps<T> {
  tab: keyof typeof catalogs;
  filters: UrlTableState | (ReturnType<typeof useSkillFilters> & { tags: string[] });
  optionsFor: (row: T) => string[];
  matches: (row: T) => boolean;
  metadata: ColumnDef<T>[];
  renderDetail: (row: T) => React.ReactNode;
}

function ResourcePane<T extends Resource>(props: ResourcePaneProps<T>) {
  const { tab, filters, optionsFor, matches, selected, selectedId, onSelect } = props;
  const { data, isPending: loading, isError: error, refetch } = props.query;
  const onRetry = () => void refetch();
  const { t } = useTranslation();
  const { field, icon: Icon, all } = catalogs[tab];
  const noun = t(`publicModelHub.${tab}Pane.noun`);
  const loadingMessage =
    tab === "skills" ? t("publicModelHub.catalog.loadingSkills") : t(`aiHub.publicModelHub.${tab}.loading`);
  const [chosen, setChosen] = React.useState<string[]>([]);
  const rows = data ?? [];
  const options = React.useMemo(() => filterOptions(data ?? [], optionsFor), [data, optionsFor]);
  const shown = rows.filter(
    (row) => matches(row) && (chosen.length === 0 || optionsFor(row).some((option) => chosen.includes(option))),
  );
  const selection =
    selected === null ? [] : rows.filter((row) => (selectedId ? row.catalogId === selectedId : row.name === selected));
  const opened = selection.length === 1 ? selection[0] : undefined;
  const details = () => {
    if (opened) return props.renderDetail(opened);
    if (!selected) return null;
    if (error) return <LoadFailed noun={noun} onRetry={onRetry} />;
    if (selection.length > 1) {
      return <p className="p-6 text-sm">{t("publicModelHub.resourcePane.ambiguous", { name: selected })}</p>;
    }
    return <NotListed name={selected} />;
  };
  const showRefreshError = error && shown.length > 0;
  const filtered = ("active" in filters ? filters.active : Boolean(filters.search.trim())) || chosen.length > 0;
  const clear = () => {
    if ("clear" in filters) filters.clear();
    else filters.setSearch("");
    setChosen([]);
  };
  const columns: ColumnDef<T>[] = [
    {
      accessorKey: "name",
      header: ({ column }) => <DataTableSortHeader column={column} title={t(`publicModelHub.catalog.${field}`)} />,
      meta: { skeleton: "twoLine", className: "min-w-48 whitespace-normal" },
      cell: ({ row }) => <ResourceLink item={row.original} selected={row.original === opened} onSelect={onSelect} />,
    },
    ...props.metadata,
  ];
  return (
    <div
      data-slot="catalog-layout"
      className="grid min-w-0 grid-cols-[220px_minmax(0,1fr)] gap-8 catalog-narrow:grid-cols-1"
    >
      <CatalogFilters count={chosen.length} onClear={() => setChosen([])}>
        <CatalogFilter
          label={t(`publicModelHub.${tab}Pane.filterLabel`)}
          options={options}
          values={chosen}
          onChange={setChosen}
        >
          <Button
            variant="ghost"
            size="sm"
            className="w-full justify-between"
            aria-pressed={chosen.length === 0}
            onClick={() => setChosen([])}
          >
            {t(`publicModelHub.catalog.${all}`)}
            <span className="text-xs text-muted-foreground tabular-nums">{loading ? "-" : rows.length}</span>
          </Button>
        </CatalogFilter>
      </CatalogFilters>
      <div data-slot="catalog-results" className="flex min-w-0 flex-col gap-4">
        <div data-slot="catalog-toolbar" className="flex flex-wrap items-center gap-3">
          {"tags" in filters ? (
            <SkillFilters {...filters} active={filtered} clear={clear} />
          ) : (
            <SearchInput
              value={filters.search}
              onChange={filters.setSearch}
              placeholder={t("publicModelHub.resourcePane.search", { noun })}
            />
          )}
        </div>
        <div data-slot="catalog-count" className="text-sm text-muted-foreground tabular-nums" aria-live="polite">
          {loading ? loadingMessage : !error && t(`publicModelHub.catalog.${field}Count`, { count: shown.length })}
        </div>
        {showRefreshError && <LoadFailed noun={noun} onRetry={onRetry} />}
        <div data-slot="catalog-table" aria-busy={loading}>
          <DataTable
            data={shown}
            sortingMode="client"
            sorting={filters.sorting}
            onSortingChange={filters.onSortingChange}
            columns={columns}
            getRowId={(row) => row.catalogId ?? row.name}
            isLoading={loading}
            loadingMessage={loadingMessage}
            isError={error}
            errorMessage={t("publicModelHub.loadFailed.title", { noun })}
            onRetry={onRetry}
            rowClassName={(row) => (row.original === opened ? "bg-muted/50" : "")}
            noDataMessage={
              <NoResults icon={<Icon />} noun={noun} query={filters.search} onClear={filtered ? clear : undefined} />
            }
          />
        </div>
      </div>
      <CatalogDetails name={selected} loading={loading} onClose={() => onSelect(null)}>
        {details()}
      </CatalogDetails>
    </div>
  );
}

const skillDomains = (skill: Plugin) => (skill.domain ? [skill.domain] : []);
const agentTags = (agent: AgentCard) => (agent.skills ?? []).flatMap((skill) => skill.tags ?? []);
const serverTransports = (server: MCPServerData) => (server.transport ? [server.transport] : []);

export function SkillsPane(props: PaneProps<Plugin>) {
  const filters = useSkillFilters();
  return (
    <ResourcePane
      {...props}
      tab="skills"
      filters={{ ...filters, tags: skillTags(props.query.data ?? []) }}
      optionsFor={skillDomains}
      matches={(skill) => matchesSkillFilters(skill, filters)}
      metadata={getSkillMetadataColumns<Plugin>()}
      renderDetail={(skill) => <SkillInspector skill={skill} />}
    />
  );
}

const tableDefaults = { defaultPageSize: 50, defaultSort: { id: "name", desc: false }, filterColumns: [] } as const;

function metadataColumns<T>(columns: ColumnDef<T>[], primary: string, ...secondary: string[]) {
  return columns
    .filter(({ id }) => id === primary || (id && secondary.includes(id)))
    .map((column) =>
      column.id === primary ? column : { ...column, meta: { ...column.meta, className: "hidden sm:table-cell" } },
    );
}

export function AgentsPane(props: PaneProps<AgentCard>) {
  const filters = useUrlTableState({ ...tableDefaults, keyPrefix: "agents_", sortFields: ["name", "version"] });
  const metadata = metadataColumns(getPublicAgentHubColumns(), "version", "provider", "skills");
  return (
    <ResourcePane
      {...props}
      tab="agents"
      filters={filters}
      optionsFor={agentTags}
      matches={(agent) =>
        matchesSearchTerm(filters.search, [
          agent.name,
          agent.description,
          agent.provider?.organization,
          ...(agent.skills ?? []).map((skill) => skill.name),
          ...agentTags(agent),
        ])
      }
      metadata={metadata}
      renderDetail={(agent) => <AgentInspector agent={agent} />}
    />
  );
}

export function McpPane(props: PaneProps<MCPServerData>) {
  const filters = useUrlTableState({
    ...tableDefaults,
    keyPrefix: "mcp_",
    sortFields: ["name", "transport", "auth_type"],
  });
  const metadata = metadataColumns(getPublicMCPHubColumns(mcpAuthLabel), "transport", "auth_type");
  return (
    <ResourcePane
      {...props}
      tab="mcp"
      filters={filters}
      optionsFor={serverTransports}
      matches={(server) =>
        matchesSearchTerm(filters.search, [
          server.name,
          server.server_name,
          server.alias,
          server.description,
          server.transport,
        ])
      }
      metadata={metadata}
      renderDetail={(server) => <McpInspector server={server} />}
    />
  );
}
