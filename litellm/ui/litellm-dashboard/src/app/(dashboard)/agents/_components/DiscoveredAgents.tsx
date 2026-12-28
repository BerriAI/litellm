import { Bot, Cloud, ExternalLink, Info, Search, TriangleAlert, X } from "lucide-react";
import { useMemo, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";

import type { Agent } from "@/components/agents/types";
import type { Team } from "@/components/key_team_helpers/key_list";
import { Alert, AlertAction, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import { DataTable, useUrlTableState, type UrlTableStateOptions } from "@/components/shared/DataTable";
import { Button, buttonVariants } from "@/components/ui/button";
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty";
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from "@/components/ui/input-group";
import { Spinner } from "@/components/ui/spinner";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { toast } from "@/lib/toast";
import { filterBySearchTerm } from "@/utils/searchUtils";

import AddAgentForm from "./add_agent_form";
import { DiscoveredAccounts } from "./DiscoveredAccounts";
import { getAgentColumns, type AgentRow } from "./DiscoveredTableColumns";
import { addAgentPrefill } from "./discoveryPrefill";
import { isUnmatched, matchOf } from "./discoveryMatch";
import { accountStatus } from "./discoveryRows";
import type { Source } from "./discoveryTypes";
import { type Controls, SyncIcon, useScanning } from "./ScanControls";
import { useDiscovery, type Discovery } from "./useDiscovery";

const DOCS_URL = "https://docs.litellm.ai/docs/a2a_agent_discovery";

const VIEWS = ["all", "unmatched", "removed"] as const;
type View = (typeof VIEWS)[number];

const TABLE_STATE = {
  sortFields: ["agent", "account", "litellm", "last_seen"],
  defaultSort: { id: "litellm", desc: false },
  defaultPageSize: 25,
  filterColumns: ["view"],
  keyPrefix: "discovered_",
} satisfies UrlTableStateOptions<"view">;

function NoAccounts() {
  const { t } = useTranslation();
  return (
    <Empty className="border">
      <EmptyHeader>
        <EmptyMedia variant="icon">
          <Cloud />
        </EmptyMedia>
        <EmptyTitle className="text-sm">{t("agents.discovery.empty.noAccounts")}</EmptyTitle>
        <EmptyDescription>{t("agents.discovery.empty.noAccountsHint")}</EmptyDescription>
      </EmptyHeader>
      <EmptyContent>
        <a
          className={buttonVariants({ variant: "outline", size: "sm" })}
          href={DOCS_URL}
          target="_blank"
          rel="noreferrer"
        >
          {t("agents.discovery.empty.docs")}
          <ExternalLink />
        </a>
      </EmptyContent>
    </Empty>
  );
}

function EmptyRows({ title, icon, action }: { title: string; icon?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center gap-1 py-6">
      <div className="mb-1 flex size-10 items-center justify-center rounded-lg bg-muted text-muted-foreground">
        {icon ?? <Bot className="size-5" />}
      </div>
      <div className="text-sm font-medium text-foreground">{title}</div>
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}

/** Why there are no agents yet, while the accounts have not all had a first scan or none could be read. */
function firstScan(sources: readonly Source[], stopped: boolean): "scanning" | "failed" | undefined {
  const active = sources.filter((s) => s.state === "active");
  if (!stopped && active.some((s) => s.result === null)) return "scanning";
  const none = sources.every((s) => !s.successful_finish) && sources.some((s) => s.result === "failed");
  return none && active.every((s) => s.result !== null) ? "failed" : undefined;
}

function ScanningOff({ controls }: { controls?: Controls }) {
  const { t } = useTranslation();
  return (
    <Alert variant="warning" className="items-center *:[svg]:row-span-1 *:[svg]:translate-y-0 *:[svg]:self-center">
      <Info />
      <AlertTitle className="leading-7">{t("agents.discovery.off")}</AlertTitle>
      {controls && <TurnOn controls={controls} />}
    </Alert>
  );
}

function TurnOn({ controls }: { controls: Controls }) {
  const { t } = useTranslation();
  const { busy, problem, write } = useScanning(true, controls);
  return (
    <>
      {problem && <AlertDescription>{t(`agents.discovery.errors.${problem}`)}</AlertDescription>}
      <AlertAction>
        <Button variant="outline" size="sm" className="text-foreground" disabled={busy} onClick={write}>
          {t("agents.discovery.turnOn")}
        </Button>
      </AlertAction>
    </>
  );
}

function Outdated({ onRetry }: { onRetry: () => void }) {
  const { t } = useTranslation();
  return (
    <Alert variant="warning" className="items-center *:[svg]:row-span-1 *:[svg]:translate-y-0 *:[svg]:self-center">
      <Info />
      <AlertTitle className="leading-7">{t("agents.discovery.errors.unavailable")}</AlertTitle>
      <AlertAction>
        <Button variant="outline" size="sm" className="text-foreground" onClick={onRetry}>
          {t("shared.errorState.retry")}
        </Button>
      </AlertAction>
    </Alert>
  );
}

function SyncAll({ sources, discovery }: { sources: readonly Source[]; discovery: Discovery }) {
  const { t } = useTranslation();
  const active = sources.filter((s) => s.state === "active");
  const spinning = sources.some(discovery.isSyncing);

  // A refused or delayed check leaves nothing to see on this button, so say why.
  async function syncAll() {
    const results = await Promise.all(active.map((s) => discovery.sync(s.source_id)));
    const refused = results.flatMap((r) => (r && "refused" in r ? [r.refused] : []))[0];
    if (refused) return void toast.error(t(`agents.discovery.errors.${refused}`));
    const times = results.flatMap((r) => (r && "eligible" in r ? [Date.parse(r.eligible)] : []));
    const first = Math.min(...times);
    if (times.length && first - Date.now() > 30000)
      toast.info(t("agents.discovery.queued", { time: new Date(first).toLocaleTimeString() }));
  }

  return (
    <Button
      variant="outline"
      className="data-disabled:cursor-not-allowed data-disabled:opacity-50"
      disabled={spinning || !active.length || discovery.health?.stopped}
      focusableWhenDisabled
      onClick={() => void syncAll()}
    >
      <SyncIcon spinning={spinning} />
      <span className="max-lg:sr-only">{t("agents.discovery.sync")}</span>
    </Button>
  );
}

/** The accounts a scan could not read, so a short list is never mistaken for a complete one. */
function ScanProblems({ failed, onOpen }: { failed: readonly { name: string; reason: string }[]; onOpen: () => void }) {
  const { t } = useTranslation();
  if (!failed.length) return null;
  const [{ name, reason }] = failed;
  return (
    <Alert variant="error">
      <TriangleAlert />
      <AlertTitle>
        {failed.length === 1
          ? t("agents.discovery.problem.one", { name })
          : t("agents.discovery.problem.many", { count: failed.length })}
      </AlertTitle>
      <AlertDescription>
        {failed.length === 1 ? reason : failed.map((f) => f.name).join(t("agents.discovery.listSeparator"))}
      </AlertDescription>
      <AlertAction>
        <Button variant="outline" size="sm" className="text-foreground" onClick={onOpen}>
          {t("agents.discovery.problem.view")}
        </Button>
      </AlertAction>
    </Alert>
  );
}

interface ToolbarProps {
  search: string;
  onSearch: (value: string) => void;
  view: View;
  onView: (view: View) => void;
  counts?: Record<"all" | "unmatched", number>;
}

function Segments({ view, onView, counts }: Pick<ToolbarProps, "view" | "onView" | "counts">) {
  const { t } = useTranslation();
  return (
    <ToggleGroup
      variant="outline"
      spacing={0}
      value={[view]}
      onValueChange={(next) => {
        const chosen = VIEWS.find((value) => value === next[0]);
        if (chosen) onView(chosen);
      }}
    >
      {VIEWS.map((value) => (
        <ToggleGroupItem key={value} value={value} className="gap-1.5 aria-pressed:text-foreground">
          {t(`agents.discovery.views.${value}`)}
          {value !== "removed" && counts && (
            <span className="text-xs font-normal text-muted-foreground tabular-nums">{counts[value]}</span>
          )}
        </ToggleGroupItem>
      ))}
    </ToggleGroup>
  );
}

function SearchInput({ search, onSearch }: Pick<ToolbarProps, "search" | "onSearch">) {
  const { t } = useTranslation();
  return (
    <InputGroup className="w-64 max-lg:w-full">
      <InputGroupAddon>
        <Search className="size-4 text-muted-foreground" />
      </InputGroupAddon>
      <InputGroupInput
        aria-label={t("agents.discovery.search")}
        placeholder={t("agents.discovery.search")}
        value={search}
        onChange={(e) => onSearch(e.target.value)}
      />
      {search && (
        <InputGroupAddon align="inline-end">
          <InputGroupButton size="icon-xs" aria-label={t("agents.table.clearSearch")} onClick={() => onSearch("")}>
            <X />
          </InputGroupButton>
        </InputGroupAddon>
      )}
    </InputGroup>
  );
}

interface DiscoveredAgentsProps {
  token: string;
  canWrite: boolean;
  /** Every registered agent, to link a cloud agent to its LiteLLM one. */
  agents: readonly Agent[];
  teams?: Team[] | null;
  onOpenAgent: (agentId: string) => void;
  onAgentAdded: () => void;
}

export function DiscoveredAgents({ token, canWrite, agents, teams, onOpenAgent, onAgentAdded }: DiscoveredAgentsProps) {
  const { t } = useTranslation();
  const url = useUrlTableState(TABLE_STATE);
  const filter = (column: string) => String(url.columnFilters.find((f) => f.id === column)?.value ?? "");
  const view = VIEWS.find((value) => value === filter("view")) ?? "all";
  const discovery = useDiscovery(token, view === "removed");
  const [adding, setAdding] = useState<ReturnType<typeof addAgentPrefill>>();
  const { health, listed, now, failed, revoked } = discovery;

  const sources = useMemo(
    () => health?.sources.filter((s) => s.state !== "retired").toSorted((a, b) => a.name.localeCompare(b.name)) ?? [],
    [health],
  );
  const controls = canWrite ? { token, onChanged: discovery.changed, onAccessLost: discovery.accessLost } : undefined;

  const setView = (next: View) => url.onColumnFiltersChange(() => [{ id: "view", value: next === "all" ? "" : next }]);
  const [accountsOpen, setAccountsOpen] = useState(false);

  const list = view === "removed" ? discovery.missing : listed;
  const rows = useMemo<AgentRow[]>(() => {
    const byId = new Map(sources.map((s) => [s.source_id, s]));
    const all = list ?? [];
    const shown = view === "unmatched" ? all.filter(isUnmatched) : all;
    const named = shown.map((agent) => ({ agent, source: byId.get(agent.source_id) }));
    // Sorting is stable, so agents that tie on the sorted column stay in name order.
    return filterBySearchTerm(named, url.search, ({ agent, source }) => [
      agent.name,
      agent.external_id,
      source?.name,
    ]).toSorted((a, b) => a.agent.name.localeCompare(b.agent.name));
  }, [list, sources, view, url.search]);

  const problems = sources.flatMap((source) => {
    const { tone, text } = accountStatus(source, discovery.isSyncing(source), now, t);
    if (tone !== "error") return [];
    const denied = source.state === "active" && source.error === "denied";
    const reason = denied ? t("agents.discovery.problem.denied", { credential: source.credential_name }) : text;
    return [{ name: source.name, reason }];
  });

  const counts = useMemo(() => {
    if (!listed) return undefined;
    return { all: listed.length, unmatched: listed.filter(isUnmatched).length };
  }, [listed]);

  const columns = useMemo(() => {
    const canAdd = canWrite && view !== "removed";
    const add = ({ agent, source }: Required<AgentRow>) => setAdding(addAgentPrefill(agent, source));
    const agentId = (name: string) => agents.find((a) => a.agent_name === name)?.agent_id;
    const deps = { now, agentId, onOpenAgent, onAdd: canAdd ? add : undefined };
    return getAgentColumns(deps);
  }, [now, agents, onOpenAgent, canWrite, view]);

  function emptyTitle() {
    if (url.search) return t("agents.discovery.empty.noMatch");
    if (view === "removed") return t("agents.discovery.empty.noRemoved");
    const checked = list?.length && !list.some((agent) => matchOf(agent) === "unchecked");
    if (view === "unmatched" && checked) return t("agents.discovery.empty.allMatched");
    return t("agents.discovery.empty.noAgents");
  }

  function emptyRows() {
    const unfiltered = view !== "removed" && !url.search;
    const nothingFound = unfiltered && list && !list.length;
    const waiting = nothingFound ? firstScan(sources, health?.stopped ?? false) : undefined;
    if (waiting === "scanning")
      return <EmptyRows title={t("agents.discovery.empty.scanning")} icon={<Spinner className="size-5" />} />;
    if (waiting === "failed") {
      const open = (
        <Button variant="outline" size="sm" onClick={() => setAccountsOpen(true)}>
          {t("agents.discovery.accounts")}
        </Button>
      );
      return <EmptyRows title={t("agents.discovery.empty.scanFailed")} action={open} />;
    }
    return <EmptyRows title={emptyTitle()} />;
  }

  if (health && !sources.length) return <NoAccounts />;

  const unreachable = revoked || (failed && !list);
  return (
    <section className="flex flex-col gap-4">
      {health?.stopped && <ScanningOff controls={controls} />}
      <ScanProblems failed={problems} onOpen={() => setAccountsOpen(true)} />
      {failed && !unreachable && <Outdated onRetry={() => discovery.changed()} />}
      <DataTable
        data={rows}
        columns={columns}
        getRowId={({ agent }) => `${agent.source_id}:${agent.external_id}`}
        sortingMode="client"
        sorting={url.sorting}
        onSortingChange={url.onSortingChange}
        paginationMode="client"
        pagination={url.pagination}
        onPaginationChange={url.onPaginationChange}
        isLoading={!list && !unreachable}
        isError={unreachable}
        errorMessage={t(revoked ? "agents.discovery.revoked" : "agents.discovery.errors.unavailable")}
        onRetry={() => discovery.changed()}
        noDataMessage={emptyRows()}
        size="compact"
        toolbar={() => (
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 max-lg:contents">
              <SearchInput search={url.search} onSearch={url.setSearch} />
              <Segments view={view} onView={setView} counts={counts} />
            </div>
            <div className="ml-auto flex flex-wrap items-center gap-2">
              {health && (
                <Button variant="outline" onClick={() => setAccountsOpen(true)}>
                  <Cloud className="max-lg:hidden" />
                  {t("agents.discovery.accounts")}
                </Button>
              )}
              {canWrite && health && <SyncAll sources={sources} discovery={discovery} />}
            </div>
          </div>
        )}
      />
      <DiscoveredAccounts
        open={accountsOpen}
        onOpenChange={setAccountsOpen}
        sources={sources}
        discovery={discovery}
        controls={controls}
      />
      {adding && (
        <AddAgentForm
          visible
          initial={adding}
          accessToken={token}
          teams={teams}
          onClose={() => setAdding(undefined)}
          onSuccess={() => {
            onAgentAdded();
            discovery.changed();
          }}
        />
      )}
    </section>
  );
}
