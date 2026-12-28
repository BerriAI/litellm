import { Bot, Cloud, ExternalLink, Info, TriangleAlert } from "lucide-react";
import { useMemo, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";

import type { Agent } from "@/components/agents/types";
import type { Team } from "@/components/key_team_helpers/key_list";
import { Alert, AlertAction, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import {
  DataTable,
  DataTableToolbar,
  useUrlTableState,
  type UrlTableStateOptions,
} from "@/components/shared/DataTable";
import { Button, buttonVariants } from "@/components/ui/button";
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty";
import { Spinner } from "@/components/ui/spinner";
import { toast } from "@/lib/toast";
import { filterBySearchTerm } from "@/utils/searchUtils";

import AddAgentForm from "./add_agent_form";
import { AddDiscoveredAgentDialog } from "./AddDiscoveredAgentDialog";
import { DiscoveredAccounts } from "./DiscoveredAccounts";
import { DiscoveredFilters, filterChoices, filterName, FILTERS, type Filter } from "./DiscoveredFilters";
import { getAgentColumns, type AgentRow } from "./DiscoveredTableColumns";
import { addAgentPrefill } from "./discoveryPrefill";
import { isUnmatched, matchOf } from "./discoveryMatch";
import { accountStatus } from "./discoveryRows";
import type { Source } from "./discoveryTypes";
import { type Controls, useScanning } from "./ScanControls";
import { useDiscovery, type Discovery } from "./useDiscovery";

const DOCS_URL = "https://docs.litellm.ai/docs/a2a_agent_discovery";

const TABLE_STATE = {
  sortFields: ["agent", "account", "litellm", "last_seen"],
  defaultSort: { id: "litellm", desc: false },
  defaultPageSize: 25,
  filterColumns: FILTERS,
  keyPrefix: "discovered_",
} satisfies UrlTableStateOptions<Filter>;

const keeps = (wanted: string, actual?: string) => !wanted || wanted === actual;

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

/** Scans every active account now, and says why when a scan is refused or has to wait. */
function useScanAll(sources: readonly Source[], discovery: Discovery) {
  const { t } = useTranslation();
  const active = sources.filter((s) => s.state === "active");

  async function scan() {
    const results = await Promise.all(active.map((s) => discovery.sync(s.source_id)));
    const refused = results.flatMap((r) => (r && "refused" in r ? [r.refused] : []))[0];
    if (refused) return void toast.error(t(`agents.discovery.errors.${refused}`));
    const times = results.flatMap((r) => (r && "eligible" in r ? [Date.parse(r.eligible)] : []));
    const first = Math.min(...times);
    if (times.length && first - Date.now() > 30000)
      toast.info(t("agents.discovery.queued", { time: new Date(first).toLocaleTimeString() }));
  }

  const possible = active.length > 0 && !discovery.health?.stopped;
  return { scanAll: possible ? () => void scan() : undefined, scanning: sources.some(discovery.isSyncing) };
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
  const filter = (column: Filter) => String(url.columnFilters.find((f) => f.id === column)?.value ?? "");
  const [status, cloud, account] = FILTERS.map(filter);
  const removed = status === "removed";
  const discovery = useDiscovery(token, removed);
  const [adding, setAdding] = useState<Required<AgentRow>>();
  const [form, setForm] = useState<ReturnType<typeof addAgentPrefill>>();
  const { health, listed, now, failed, revoked } = discovery;

  const sources = useMemo(
    () => health?.sources.filter((s) => s.state !== "retired").toSorted((a, b) => a.name.localeCompare(b.name)) ?? [],
    [health],
  );
  const controls = canWrite ? { token, onChanged: discovery.changed, onAccessLost: discovery.accessLost } : undefined;

  const [accountsOpen, setAccountsOpen] = useState(false);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const choices = filterChoices(sources, t);

  const list = removed ? discovery.missing : listed;
  const rows = useMemo<AgentRow[]>(() => {
    const byId = new Map(sources.map((s) => [s.source_id, s]));
    const named = (list ?? [])
      .map((agent) => ({ agent, source: byId.get(agent.source_id) }))
      .filter(
        ({ agent, source }) =>
          (removed || keeps(status, isUnmatched(agent) ? "unmatched" : matchOf(agent))) &&
          keeps(cloud, source?.provider) &&
          keeps(account, agent.source_id),
      );
    // Sorting is stable, so agents that tie on the sorted column stay in name order.
    return filterBySearchTerm(named, url.search, ({ agent, source }) => [
      agent.name,
      agent.external_id,
      source?.name,
    ]).toSorted((a, b) => a.agent.name.localeCompare(b.agent.name));
  }, [list, sources, status, removed, cloud, account, url.search]);

  const { scanAll, scanning } = useScanAll(sources, discovery);
  const problems = sources.flatMap((source) => {
    const { tone, text } = accountStatus(source, discovery.isSyncing(source), now, t);
    if (tone !== "error") return [];
    const denied = source.state === "active" && source.error === "denied";
    const reason = denied ? t("agents.discovery.problem.denied", { credential: source.credential_name }) : text;
    return [{ name: source.name, reason }];
  });

  const refresh = () => {
    onAgentAdded();
    discovery.changed();
  };

  function added({ agent_id, agent_name }: { agent_id: string; agent_name: string }) {
    const openIt = (
      <Button variant="link" className="h-auto p-0 text-xs" onClick={() => onOpenAgent(agent_id)}>
        {t("agents.discovery.openAgent")}
      </Button>
    );
    toast.success(t("agents.discovery.added", { name: agent_name }), { description: openIt });
    setAdding(undefined);
    refresh();
  }

  const columns = useMemo(() => {
    const canAdd = canWrite && !removed;
    const agentId = (name: string) => agents.find((a) => a.agent_name === name)?.agent_id;
    const deps = { now, agentId, onOpenAgent, onAdd: canAdd ? setAdding : undefined };
    return getAgentColumns(deps);
  }, [now, agents, onOpenAgent, canWrite, removed]);

  function emptyTitle() {
    if (url.search || cloud || account) return t("agents.discovery.empty.noMatch");
    if (removed) return t("agents.discovery.empty.noRemoved");
    if (status === "unmatched" && list?.length && list.every((agent) => matchOf(agent) === "matched"))
      return t("agents.discovery.empty.allMatched");
    if (status && list?.length) return t("agents.discovery.empty.noMatch");
    return t("agents.discovery.empty.noAgents");
  }

  function emptyRows() {
    const unfiltered = !removed && !url.search;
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
        filterMode="server"
        columnFilters={url.columnFilters}
        onColumnFiltersChange={url.onColumnFiltersChange}
        paginationMode="client"
        pagination={url.pagination}
        onPaginationChange={url.onPaginationChange}
        isLoading={!list && !unreachable}
        isError={unreachable}
        errorMessage={t(revoked ? "agents.discovery.revoked" : "agents.discovery.errors.unavailable")}
        onRetry={() => discovery.changed()}
        noDataMessage={emptyRows()}
        size="compact"
        toolbar={(table) => (
          <>
            <DataTableToolbar
              table={table}
              searchValue={url.search}
              onSearchChange={url.setSearch}
              searchPlaceholder={t("agents.discovery.search")}
              onRefresh={canWrite ? scanAll : undefined}
              isRefreshing={scanning}
              showViewOptions={false}
              onOpenFilters={() => setFiltersOpen(true)}
              filterLabels={Object.fromEntries(FILTERS.map((id) => [id, choices[id].label]))}
              formatFilterValue={(id, value) => filterName(choices, id, value)}
            >
              {health && (
                <Button variant="outline" size="sm" onClick={() => setAccountsOpen(true)}>
                  <Cloud />
                  {t("agents.discovery.accounts")}
                </Button>
              )}
            </DataTableToolbar>
            <DiscoveredFilters table={table} choices={choices} open={filtersOpen} onOpenChange={setFiltersOpen} />
          </>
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
        <AddDiscoveredAgentDialog
          {...adding}
          token={token}
          scanCredentials={new Set(health?.sources.map((s) => s.credential_name))}
          onClose={() => setAdding(undefined)}
          onAdded={added}
          onMoreOptions={(prefill) => {
            setAdding(undefined);
            setForm(prefill);
          }}
        />
      )}
      {form && (
        <AddAgentForm
          visible
          initial={form}
          accessToken={token}
          teams={teams}
          onClose={() => setForm(undefined)}
          onSuccess={refresh}
        />
      )}
    </section>
  );
}
