"use client";

import type { ColumnDef } from "@tanstack/react-table";
import { Bot, Puzzle, Server } from "lucide-react";
import * as React from "react";
import { useTranslation } from "react-i18next";

import type { Plugin } from "@/components/claude_code_plugins/types";
import type { AgentCard, MCPServerData } from "@/components/PublicModelHubTableColumns";
import { DataTableSortHeader } from "@/components/shared/DataTable/DataTableSortHeader";
import { DataTable } from "@/components/shared/DataTable";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { SkillFilters } from "@/components/claude_code_plugins/SkillFilters";
import { getSkillMetadataColumns } from "@/components/claude_code_plugins/SkillMetadataColumns";
import { useSkillFilters, matchesSkillFilters, skillTags } from "@/components/claude_code_plugins/skillCatalog";
import { matchesSearchTerm } from "@/utils/searchUtils";

import { AgentInspector } from "./AgentInspector";
import { CatalogDetails } from "./CatalogDetails";
import { CatalogFilters } from "./CatalogFilters";
import { mcpAuthLabel } from "./hubFormat";
import { LoadFailed, NoResults, NotListed } from "./HubEmpty";
import { Badges, SearchInput } from "./HubParts";
import { McpInspector } from "./McpInspector";
import { SkillInspector } from "./SkillInspector";
import { useOpenHref } from "./useHubUrlState";

interface PaneProps<T> {
  rows: T[] | undefined;
  loading: boolean;
  error: boolean;
  onRetry: () => void;
  selected: string | null;
  onSelect: (key: string | null) => void;
}

function CatalogLink({
  name,
  description,
  note,
  selected,
  onSelect,
}: {
  name: string;
  description?: string | null;
  note?: string | null;
  selected: string | null;
  onSelect: (key: string | null) => void;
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
      {note && <span className="text-xs whitespace-normal text-muted-foreground">{note}</span>}
    </a>
  );
}

const facetOptions = <T,>(rows: T[], values: (row: T) => string[]) =>
  [...new Set(rows.flatMap(values))].sort().map((value) => ({
    value,
    count: rows.filter((row) => values(row).includes(value)).length,
  }));

function FacetFilter({
  label,
  allLabel,
  total,
  options,
  values,
  onChange,
}: {
  label: string;
  allLabel: string;
  total: React.ReactNode;
  options: { value: string; count: number }[];
  values: string[];
  onChange: (values: string[]) => void;
}) {
  return (
    <fieldset data-slot="catalog-filter-section" className="min-w-0">
      <legend className="mb-3 text-sm font-medium">{label}</legend>
      <div className="flex flex-col gap-3">
        <Button
          variant="ghost"
          size="sm"
          className="w-full justify-between"
          aria-pressed={values.length === 0}
          onClick={() => onChange([])}
        >
          {allLabel}
          <span className="text-xs text-muted-foreground tabular-nums">{total}</span>
        </Button>
        {options.map(({ value, count }) => (
          <label key={value} className="flex cursor-pointer items-center gap-2.5 text-sm">
            <Checkbox
              checked={values.includes(value)}
              onCheckedChange={(checked) =>
                onChange(checked ? [...values, value] : values.filter((chosen) => chosen !== value))
              }
            />
            <span className="min-w-0 flex-1 wrap-anywhere">{value}</span>
            <span aria-hidden="true" className="text-xs text-muted-foreground tabular-nums">
              {count}
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

interface ResourcePaneProps<T> extends PaneProps<T> {
  noun: string;
  icon: React.ReactNode;
  title: string;
  name: (row: T) => string;
  description: (row: T) => string | null | undefined;
  facet: { label: string; allLabel: string; values: (row: T) => string[] };
  columns: ColumnDef<T>[];
  countLabel: (count: number) => string;
  renderDetail: (row: T) => React.ReactNode;
}

function ResourcePane<T>({
  rows,
  loading,
  error,
  onRetry,
  selected,
  onSelect,
  noun,
  icon,
  title,
  name,
  description,
  facet,
  columns,
  countLabel,
  renderDetail,
}: ResourcePaneProps<T>) {
  const { t } = useTranslation();
  const [query, setQuery] = React.useState("");
  const [chosen, setChosen] = React.useState<string[]>([]);
  const all = rows ?? [];
  const shown = all.filter(
    (row) =>
      matchesSearchTerm(query, [name(row), description(row)]) &&
      (chosen.length === 0 || facet.values(row).some((value) => chosen.includes(value))),
  );
  const opened = all.find((row) => name(row) === selected);
  const missingName = opened === undefined && !loading ? selected : null;
  const showRefreshError = error && !loading && shown.length > 0;
  const filtered = query.trim() !== "" || chosen.length > 0;
  const clear = () => {
    setQuery("");
    setChosen([]);
  };
  const loadingLabel = t("publicModelHub.catalog.loading", { noun });
  const nameColumn: ColumnDef<T> = {
    id: "name",
    accessorFn: name,
    header: ({ column }) => <DataTableSortHeader column={column} title={title} />,
    meta: { skeleton: "twoLine", className: "min-w-48 whitespace-normal" },
    cell: ({ row }) => (
      <CatalogLink
        name={name(row.original)}
        description={description(row.original)}
        selected={selected}
        onSelect={onSelect}
      />
    ),
  };

  return (
    <div
      data-slot="catalog-layout"
      className="grid min-w-0 grid-cols-[220px_minmax(0,1fr)] gap-8 catalog-narrow:grid-cols-1"
    >
      <CatalogFilters count={chosen.length} onClear={() => setChosen([])}>
        <FacetFilter
          label={facet.label}
          allLabel={facet.allLabel}
          total={loading ? "-" : all.length}
          options={facetOptions(all, facet.values)}
          values={chosen}
          onChange={setChosen}
        />
      </CatalogFilters>
      <div data-slot="catalog-results" className="flex min-w-0 flex-col gap-4">
        <div data-slot="catalog-toolbar" className="flex flex-wrap items-center gap-3">
          <SearchInput
            value={query}
            onChange={setQuery}
            placeholder={t("publicModelHub.resourcePane.search", { noun })}
          />
        </div>
        <div data-slot="catalog-count" className="text-sm text-muted-foreground tabular-nums" aria-live="polite">
          {loading ? loadingLabel : !error && countLabel(shown.length)}
        </div>
        {showRefreshError && <LoadFailed noun={noun} onRetry={onRetry} />}
        <div data-slot="catalog-table" aria-busy={loading}>
          <DataTable
            data={shown}
            sortingMode="client"
            defaultSorting={[{ id: "name", desc: false }]}
            columns={[nameColumn, ...columns]}
            getRowId={name}
            isLoading={loading}
            loadingMessage={loadingLabel}
            isError={error}
            errorMessage={t("publicModelHub.loadFailed.title", { noun })}
            onRetry={onRetry}
            rowClassName={(row) => (name(row.original) === selected ? "bg-muted/50" : "")}
            noDataMessage={<NoResults icon={icon} noun={noun} query={query} onClear={filtered ? clear : undefined} />}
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

const agentTags = (agent: AgentCard) => (agent.skills ?? []).flatMap((skill) => skill.tags ?? []);

export function AgentsPane(props: PaneProps<AgentCard>) {
  const { t } = useTranslation();
  const columns: ColumnDef<AgentCard>[] = [
    { accessorKey: "version", header: t("publicModelHub.agentInspector.facts.version"), enableSorting: false },
    {
      id: "owner",
      header: t("publicModelHub.agentInspector.facts.owner"),
      enableSorting: false,
      cell: ({ row }) => row.original.provider?.organization ?? "—",
    },
    {
      id: "tags",
      header: t("publicModelHub.agentsPane.filterLabel"),
      enableSorting: false,
      cell: ({ row }) => <Badges items={[...new Set(agentTags(row.original))]} />,
    },
  ];
  return (
    <ResourcePane<AgentCard>
      {...props}
      noun={t("publicModelHub.agentsPane.noun")}
      icon={<Bot />}
      title={t("publicModelHub.catalog.agent")}
      name={(agent) => agent.name}
      description={(agent) => agent.description}
      facet={{
        label: t("publicModelHub.agentsPane.filterLabel"),
        allLabel: t("publicModelHub.catalog.allSkillTags"),
        values: agentTags,
      }}
      columns={columns}
      countLabel={(count) => t("publicModelHub.catalog.agentCount", { count })}
      renderDetail={(agent) => <AgentInspector agent={agent} />}
    />
  );
}

export function McpPane(props: PaneProps<MCPServerData>) {
  const { t } = useTranslation();
  const columns: ColumnDef<MCPServerData>[] = [
    { accessorKey: "transport", header: t("publicModelHub.mcpInspector.facts.transport"), enableSorting: false },
    {
      id: "auth_type",
      header: t("publicModelHub.mcpInspector.facts.signIn"),
      enableSorting: false,
      cell: ({ row }) => mcpAuthLabel(row.original.auth_type),
    },
  ];
  return (
    <ResourcePane<MCPServerData>
      {...props}
      noun={t("publicModelHub.mcpPane.noun")}
      icon={<Server />}
      title={t("publicModelHub.catalog.mcpServer")}
      name={(server) => server.name}
      description={(server) => server.mcp_info?.description}
      facet={{
        label: t("publicModelHub.mcpPane.filterLabel"),
        allLabel: t("publicModelHub.catalog.allTransports"),
        values: (server) => (server.transport ? [server.transport] : []),
      }}
      columns={columns}
      countLabel={(count) => t("publicModelHub.catalog.mcpServerCount", { count })}
      renderDetail={(server) => <McpInspector server={server} />}
    />
  );
}

export function SkillsPane({ rows, loading, error, onRetry, selected, onSelect }: PaneProps<Plugin>) {
  const { t } = useTranslation();
  const filters = useSkillFilters();
  const query = filters.search;
  const [domains, setDomains] = React.useState<string[]>([]);
  const skills = React.useMemo(() => [...(rows ?? [])].sort((a, b) => a.name.localeCompare(b.name)), [rows]);
  const options = React.useMemo(() => facetOptions(skills, (skill) => (skill.domain ? [skill.domain] : [])), [skills]);
  const shown = React.useMemo(
    () =>
      skills.filter((skill) => {
        const matchesQuery = matchesSkillFilters(skill, {
          search: filters.search,
          tag: filters.tag,
          scan: filters.scan,
        });
        const matchesDomain = domains.length === 0 || domains.includes(skill.domain ?? "");
        return matchesQuery && matchesDomain;
      }),
    [skills, filters.search, filters.tag, filters.scan, domains],
  );
  const opened = skills.find((skill) => skill.name === selected);
  const missingName = opened === undefined && !loading ? selected : null;
  const showRefreshError = error && !loading && shown.length > 0;
  const filtered = filters.active || domains.length > 0;
  const clear = () => {
    filters.clear();
    setDomains([]);
  };
  const columns: ColumnDef<Plugin>[] = [
    {
      accessorKey: "name",
      header: ({ column }) => (
        <DataTableSortHeader column={column} title={t("publicModelHub.catalog.skill", { defaultValue: "Skill" })} />
      ),
      meta: { skeleton: "twoLine", className: "min-w-48 whitespace-normal" },
      cell: ({ row }) => (
        <CatalogLink
          name={row.original.name}
          description={row.original.description}
          note={row.original.domain}
          selected={selected}
          onSelect={onSelect}
        />
      ),
    },
    ...getSkillMetadataColumns<Plugin>(),
  ];
  const countOptions = {
    count: shown.length,
    defaultValue_one: "{{count}} skill",
    defaultValue_other: "{{count}} skills",
    defaultValue: "{{count}} skills",
  };

  return (
    <div
      data-slot="catalog-layout"
      className="grid min-w-0 grid-cols-[220px_minmax(0,1fr)] gap-8 catalog-narrow:grid-cols-1"
    >
      <CatalogFilters count={domains.length} onClear={() => setDomains([])}>
        <FacetFilter
          label={t("publicModelHub.catalog.domain", { defaultValue: "Domain" })}
          allLabel={t("publicModelHub.catalog.allDomains", { defaultValue: "All domains" })}
          total={loading ? "-" : skills.length}
          options={options}
          values={domains}
          onChange={setDomains}
        />
      </CatalogFilters>
      <div data-slot="catalog-results" className="flex min-w-0 flex-col gap-4">
        <div data-slot="catalog-toolbar" className="flex flex-wrap items-center gap-3">
          <SkillFilters {...filters} tags={skillTags(skills)} active={filtered} clear={clear} />
        </div>
        <div data-slot="catalog-count" className="text-sm text-muted-foreground tabular-nums" aria-live="polite">
          {loading
            ? t("publicModelHub.catalog.loadingSkills", { defaultValue: "Loading skills…" })
            : !error && t("publicModelHub.catalog.skillCount", countOptions)}
        </div>
        {showRefreshError && <LoadFailed noun={t("publicModelHub.skillsPane.noun")} onRetry={onRetry} />}
        <div data-slot="catalog-table" aria-busy={loading}>
          <DataTable
            data={shown}
            sortingMode="client"
            sorting={filters.sorting}
            onSortingChange={filters.onSortingChange}
            columns={columns}
            getRowId={(skill) => skill.name}
            isLoading={loading}
            loadingMessage={t("publicModelHub.catalog.loadingSkills", { defaultValue: "Loading skills…" })}
            isError={error}
            errorMessage={t("publicModelHub.loadFailed.title", { noun: t("publicModelHub.skillsPane.noun") })}
            onRetry={onRetry}
            rowClassName={(row) => (row.original.name === selected ? "bg-muted/50" : "")}
            noDataMessage={
              <NoResults
                icon={<Puzzle />}
                noun={t("publicModelHub.skillsPane.noun")}
                query={query}
                onClear={filtered ? clear : undefined}
              />
            }
          />
        </div>
      </div>
      <CatalogDetails name={selected} loading={loading && opened === undefined} onClose={() => onSelect(null)}>
        {opened && <SkillInspector skill={opened} />}
        {missingName !== null && !error && <NotListed name={missingName} />}
        {missingName !== null && error && <LoadFailed noun={t("publicModelHub.skillsPane.noun")} onRetry={onRetry} />}
      </CatalogDetails>
    </div>
  );
}
