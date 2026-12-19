import { createParser, parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import type { components } from "@/lib/http/schema";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { validate as isUUID } from "uuid";
import { getGlobalLitellmHeaderName, getProxyBaseUrl } from "@/components/networking";
import { ApiError, createApiClient } from "@/lib/http/client";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";

const client = createApiClient({
  getBaseUrl: () => getProxyBaseUrl(),
  getAuthHeaderName: () => getGlobalLitellmHeaderName(),
});
const base = "/v1/agents/discovery";
const notFound = (error: unknown, detail: string) =>
  error instanceof ApiError && error.status === 404 && error.message === detail;
const discoveryUnavailable = (error: unknown) =>
  (error instanceof ApiError && error.status === 401) || notFound(error, "Discovery disabled");

type Inventory = components["schemas"]["DiscoveryInventory"];
type Agent = Inventory["rows"][number];
type InventoryPage = Inventory & { source: string; state: "listed" | "missing" };
type Health = Pick<Inventory, "sources" | "stopped">;
type SyncResults = Readonly<Record<string, { message: string; after: number; queued: boolean }>>;

const filters = {
  agentSource: createParser({
    parse: (value) => (isUUID(value) ? value.toLowerCase() : null),
    serialize: String,
  }).withDefault(""),
  agentState: parseAsStringLiteral(["listed", "missing"] as const).withDefault("listed"),
  agentCursor: parseAsString.withDefault(""),
};

// Inventory and coverage can change only when one of these does. Registrations are reread every minute.
const version = ({ sources, stopped }: Health) =>
  JSON.stringify([stopped, sources.map((s) => [s.source_id, s.state, s.inventory_revision, s.stale])]);

const identity = (row: Agent) => JSON.stringify([row.source_id, row.external_id]);

function PreviousResults({ page }: { page: InventoryPage }) {
  const { t } = useTranslation();
  return (
    <p role="status" className="[overflow-wrap:anywhere]">
      {t("agents.discovery.previous", {
        source: page.sources.find((s) => s.source_id === page.source)?.name ?? t("agents.discovery.all"),
        state: t(page.state === "listed" ? "agents.discovery.listed" : "agents.discovery.missing"),
      })}
    </p>
  );
}

export function DiscoveredAgents({ token, canWrite }: { token: string; canWrite: boolean }) {
  const { t } = useTranslation();
  const localTime = (val: string) => t("format.timestamp", { val });
  const [{ agentSource: source, agentState: state, agentCursor: cursor }, setFilters] = useQueryStates(filters);
  const [refresh, setRefresh] = useState(0);
  const [page, setPage] = useState<InventoryPage>();
  const [selection, setSelection] = useState("");
  const [notice, setNotice] = useState("");
  const [advancing, setAdvancing] = useState(false);
  const [busy, setBusy] = useState(false);
  const lastLoad = useRef(0);
  const [syncResults, setSyncResults] = useState<SyncResults>({});
  const [conflict, setConflict] = useState<string>();
  const [unknownSource, setUnknownSource] = useState<string>();
  const selectionKey = JSON.stringify([source, state, cursor, refresh]);
  const healthOnly = conflict === selectionKey;
  const [revoked, setRevoked] = useState(false);

  function revoke() {
    setPage(undefined);
    setSelection("");
    setRevoked(true);
  }

  useEffect(() => {
    if (revoked) return;
    const controller = new AbortController();
    const { signal } = controller;
    const query = { state, source_id: source || undefined, cursor: cursor || undefined };
    let loading = false;
    let shown = "";
    let readAt = 0;
    /** Returns false when the inventory on screen is out of date. */
    async function refreshHealth(loadId: number) {
      const health = await client.get<Health>(base + "/sources", { accessToken: token, signal });
      if (signal.aborted) return true;
      if (!healthOnly && version(health) !== shown) return false;
      updateSync(health, loadId);
      setPage((old) => old && { ...old, ...health });
      setNotice(healthOnly ? t("agents.discovery.changed") : "");
      return true;
    }
    async function load(poll = false) {
      if (loading || signal.aborted) return;
      loading = true;
      try {
        const loadId = ++lastLoad.current;
        const healthFirst = healthOnly || (poll && shown && Date.now() - readAt < 60000);
        if (healthFirst && (await refreshHealth(loadId))) return;
        const data = await client.get<Inventory>(base + "/inventory", { accessToken: token, signal, query });
        if (!signal.aborted) {
          shown = version(data);
          readAt = Date.now();
          setPage({ ...data, source, state });
          setConflict(undefined);
          setUnknownSource(undefined);
          setNotice("");
          updateSync(data, loadId);
        }
      } catch (error) {
        if (signal.aborted) return;
        if (source && notFound(error, "Unknown source")) {
          setUnknownSource(source);
          setNotice(t("agents.discovery.unknownSource"));
          return;
        }
        if (discoveryUnavailable(error) || (error instanceof ApiError && error.status === 403)) return revoke();
        if (error instanceof ApiError && error.status === 409) {
          setPage(
            (old) =>
              old && {
                ...old,
                rows: old.rows.map((row) =>
                  row.registration === "No matching registration"
                    ? { ...row, registration: t("agents.discovery.unknown") }
                    : row,
                ),
              },
          );
          setConflict(selectionKey);
          setNotice(t("agents.discovery.changed"));
          return;
        }
        setNotice(t("agents.discovery.unavailable"));
      } finally {
        loading = false;
        if (!signal.aborted) setAdvancing(false);
      }
    }
    function updateSync(health: Health, loadId: number) {
      const queued = new Set(health.sources.filter((s) => !health.stopped && s.sync_requested).map((s) => s.source_id));
      setSyncResults((old) =>
        Object.fromEntries(
          Object.entries(old).filter(([id, result]) => loadId <= result.after || (result.queued && queued.has(id))),
        ),
      );
    }
    void load();
    function refreshVisible() {
      if (!document.hidden) void load(true);
    }
    const timer = setInterval(refreshVisible, 10000);
    document.addEventListener("visibilitychange", refreshVisible);
    return () => {
      document.removeEventListener("visibilitychange", refreshVisible);
      controller.abort();
      clearInterval(timer);
    };
  }, [token, source, state, cursor, selectionKey, t, healthOnly, revoked]);

  function startOver(filter?: { agentSource: string } | { agentState: "missing" | "listed" }) {
    void setFilters({ ...(source === unknownSource ? { agentSource: null } : {}), ...filter, agentCursor: null });
    setSelection("");
    setRefresh((value) => value + 1);
  }

  function nextPage() {
    setAdvancing(true);
    if (cursor === page?.next) {
      setRefresh((value) => value + 1);
    } else {
      void setFilters({ agentCursor: page?.next ?? null });
    }
    setSelection("");
  }

  const syncPending = (id: string) => busy || syncResults[id]?.queued;

  async function sync(id: string) {
    setBusy(true);
    function report(message: string, queued: boolean) {
      const after = lastLoad.current;
      setSyncResults((old) => ({ ...old, [id]: { message, after, queued } }));
    }
    try {
      const data = await client.post<components["schemas"]["DiscoverySyncQueued"]>(base + "/sources/" + id + "/sync", {
        accessToken: token,
      });
      report(t("agents.discovery.queued", { time: localTime(data.eligible) }), true);
    } catch (error) {
      if (discoveryUnavailable(error)) return revoke();
      const refused = error instanceof ApiError && error.status === 409;
      report(refused ? error.message : t("agents.discovery.unavailable"), false);
    } finally {
      setBusy(false);
    }
  }

  function coverage() {
    if (!page || previous) return t("agents.discovery.loading");
    if (!page.covered && page.configured) {
      return t(page.rows.length ? "agents.discovery.staleInventory" : "agents.discovery.noFreshResults");
    }
    return t(state === "listed" ? "agents.discovery.coverage" : "agents.discovery.missingCoverage", {
      count: page.count,
      covered: page.covered,
      total: page.configured,
    });
  }

  function sourceOptions() {
    const missingSource = source && !page?.sources.some((s) => s.source_id === source);
    return (
      <>
        <option value="">{t("agents.discovery.all")}</option>
        {missingSource && <option value={source}>{source}</option>}
        {page?.sources.map((s) => (
          <option value={s.source_id} key={s.source_id}>
            {s.name}
          </option>
        ))}
      </>
    );
  }

  if (revoked) return <p role="alert">{t("agents.discovery.revoked")}</p>;
  const previous = page && (page.source !== source || page.state !== state) ? page : undefined;
  const restartRequired = Boolean(previous || conflict || source === unknownSource);
  const showPagination = page && (page.next || cursor);
  return (
    <section className="space-y-4">
      <div className="flex flex-wrap gap-3">
        <select
          className="min-w-0 max-w-full"
          aria-label={t("agents.discovery.source")}
          value={source}
          onChange={(event) => startOver({ agentSource: event.target.value })}
        >
          {sourceOptions()}
        </select>
        <select
          aria-label={t("agents.discovery.status")}
          value={state}
          onChange={(event) => startOver({ agentState: event.target.value === "missing" ? "missing" : "listed" })}
        >
          <option value="listed">{t("agents.discovery.listed")}</option>
          <option value="missing">{t("agents.discovery.missing")}</option>
        </select>
        <Button variant="outline" onClick={() => startOver()}>
          {t("agents.discovery.refresh")}
        </Button>
      </div>
      <p role="status">{notice || coverage()}</p>
      {page?.sources
        .filter((s) => !source || source === s.source_id)
        .map((s) => (
          <div key={s.source_id} className="flex flex-wrap items-center gap-3 break-all">
            <strong>{s.name}</strong>
            <span>{s.scope}</span>
            {(s.unknown_wait || s.stale) && (
              <span>{s.unknown_wait && !page.stopped ? t("agents.discovery.wait") : s.stale}</span>
            )}
            {s.scanning && <span>{t("agents.discovery.scanning")}</span>}
            {s.successful_finish && (
              <span>{t("agents.discovery.lastSuccess", { time: localTime(s.successful_finish) })}</span>
            )}
            {s.quota_deadline && <span>{t("agents.discovery.retry", { time: localTime(s.quota_deadline) })}</span>}
            {syncResults[s.source_id] && <span role="status">{syncResults[s.source_id].message}</span>}
            {canWrite && s.state === "active" && (
              <Button
                aria-label={`${t("agents.discovery.sync")} ${s.name}`}
                disabled={syncPending(s.source_id) || page.stopped || s.unknown_wait}
                focusableWhenDisabled={syncPending(s.source_id)}
                onClick={() => sync(s.source_id)}
              >
                {t("agents.discovery.sync")}
              </Button>
            )}
          </div>
        ))}
      {previous && <PreviousResults page={previous} />}
      {page && (
        <Table className="table-fixed [overflow-wrap:anywhere]">
          <TableHeader>
            <TableRow>
              <TableHead>{t("agents.discovery.agent")}</TableHead>
              <TableHead>{t("agents.discovery.source")}</TableHead>
              <TableHead>{t("agents.discovery.registration")}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {page.rows.map((row) => (
              <TableRow key={identity(row)} className="align-top">
                <TableCell className="whitespace-normal">
                  <details
                    open={selection === identity(row)}
                    onToggle={(event) => {
                      if (event.currentTarget.open) setSelection(identity(row));
                      else setSelection((old) => (old === identity(row) ? "" : old));
                    }}
                  >
                    <summary>{row.name}</summary>
                    <p>{row.external_id}</p>
                    <p>{row.version}</p>
                    <p>
                      {t("agents.discovery.seen", { start: localTime(row.first_seen), end: localTime(row.last_seen) })}
                    </p>
                    {row.missing_since && <p>{t("agents.discovery.since", { time: localTime(row.missing_since) })}</p>}
                  </details>
                </TableCell>
                <TableCell className="whitespace-normal">
                  {page.sources.find((s) => s.source_id === row.source_id)?.name}
                </TableCell>
                <TableCell className="whitespace-normal">{row.registration}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      {page?.rows.length === 0 && page.covered === page.configured && <p>{t("agents.discovery.empty")}</p>}
      {showPagination && (
        <Button
          disabled={restartRequired || advancing || !page.next}
          focusableWhenDisabled={advancing || !page.next}
          onClick={nextPage}
        >
          {t("agents.discovery.next")}
        </Button>
      )}
    </section>
  );
}
