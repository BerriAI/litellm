import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import type { components } from "@/lib/http/schema";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { getGlobalLitellmHeaderName, getProxyBaseUrl } from "@/components/networking";
import { ApiError, createApiClient } from "@/lib/http/client";
import { Button } from "@/components/ui/button";

const client = createApiClient({
  getBaseUrl: () => getProxyBaseUrl(),
  getAuthHeaderName: () => getGlobalLitellmHeaderName(),
});
const base = "/v1/agents/discovery";
const revokedAccess = (error: unknown) => error instanceof ApiError && [401, 403, 404].includes(error.status);

type Inventory = components["schemas"]["DiscoveryInventory"];
type Agent = Inventory["rows"][number];
type InventoryPage = Inventory & { source: string; state: "listed" | "missing" };

const filters = {
  agentSource: parseAsString.withDefault(""),
  agentState: parseAsStringLiteral(["listed", "missing"] as const).withDefault("listed"),
  agentCursor: parseAsString.withDefault(""),
};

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
  const [{ agentSource: source, agentState: state, agentCursor: cursor }, setFilters] = useQueryStates(filters);
  const [refresh, setRefresh] = useState(0);
  const [page, setPage] = useState<InventoryPage>();
  const [selection, setSelection] = useState("");
  const [notice, setNotice] = useState("");
  const [advancing, setAdvancing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [syncResult, setSyncResult] = useState<{ id: string; message: string }>();
  const [changed, setChanged] = useState(false);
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
    async function load() {
      if (loading || signal.aborted) return;
      loading = true;
      try {
        const options = { accessToken: token, signal };
        if (changed) {
          const health = await client.get<Pick<Inventory, "sources" | "stopped">>(base + "/sources", options);
          if (!signal.aborted) {
            setPage((old) => old && { ...old, ...health });
            setNotice(t("agents.discovery.changed"));
          }
          return;
        }
        const data = await client.get<Inventory>(base + "/inventory", { ...options, query });
        if (!signal.aborted) {
          setPage({ ...data, source, state });
          setNotice("");
          setSyncResult(undefined);
        }
      } catch (error) {
        if (signal.aborted) return;
        if (revokedAccess(error)) return revoke();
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
          setChanged(true);
          setNotice(t("agents.discovery.changed"));
          return;
        }
        setNotice(t("agents.discovery.unavailable"));
      } finally {
        loading = false;
        if (!signal.aborted) setAdvancing(false);
      }
    }
    void load();
    function refreshVisible() {
      if (!document.hidden) void load();
    }
    const timer = setInterval(refreshVisible, 10000);
    document.addEventListener("visibilitychange", refreshVisible);
    return () => {
      document.removeEventListener("visibilitychange", refreshVisible);
      controller.abort();
      clearInterval(timer);
    };
  }, [token, source, state, cursor, refresh, t, changed, revoked]);

  function startOver() {
    setNotice("");
    void setFilters({ agentCursor: null });
    setSelection("");
    setChanged(false);
    setRefresh((value) => value + 1);
  }

  function changeFilter(filter: { agentSource: string } | { agentState: "missing" | "listed" }) {
    void setFilters(filter);
    startOver();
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

  async function sync(id: string) {
    setBusy(true);
    setSyncResult(undefined);
    try {
      const data = await client.post<components["schemas"]["SyncQueued"]>(base + "/sources/" + id + "/sync", {
        accessToken: token,
      });
      setSyncResult({ id, message: t("agents.discovery.queued", { time: data.eligible }) });
    } catch (error) {
      if (revokedAccess(error)) return revoke();
      setSyncResult({ id, message: t("agents.discovery.unavailable") });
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

  if (revoked) return <p role="alert">{t("agents.discovery.revoked")}</p>;
  const previous = page && (page.source !== source || page.state !== state) ? page : undefined;
  const restartRequired = Boolean(previous) || changed;
  const showPagination = page && (page.next || cursor);
  return (
    <section className="space-y-4">
      <div className="flex flex-wrap gap-3">
        <select
          className="min-w-0 max-w-full"
          aria-label={t("agents.discovery.source")}
          value={source}
          onChange={(event) => changeFilter({ agentSource: event.target.value })}
        >
          <option value="">{t("agents.discovery.all")}</option>
          {page?.sources.map((s) => (
            <option value={s.source_id} key={s.source_id}>
              {s.name}
            </option>
          ))}
        </select>
        <select
          aria-label={t("agents.discovery.status")}
          value={state}
          onChange={(event) => changeFilter({ agentState: event.target.value === "missing" ? "missing" : "listed" })}
        >
          <option value="listed">{t("agents.discovery.listed")}</option>
          <option value="missing">{t("agents.discovery.missing")}</option>
        </select>
        <Button variant="outline" onClick={startOver}>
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
            {(s.unknown_wait || s.stale) && <span>{s.unknown_wait ? t("agents.discovery.wait") : s.stale}</span>}
            {s.scanning && <span>{t("agents.discovery.scanning")}</span>}
            {s.successful_start && (
              <span>
                {s.successful_start} / {s.successful_finish}
              </span>
            )}
            {s.quota_deadline && <span>{t("agents.discovery.retry", { time: s.quota_deadline })}</span>}
            {syncResult?.id === s.source_id && <span role="status">{syncResult.message}</span>}
            {canWrite && s.state === "active" && (
              <Button
                aria-label={`${t("agents.discovery.sync")} ${s.name}`}
                disabled={busy || page.stopped || s.unknown_wait}
                focusableWhenDisabled={busy}
                onClick={() => sync(s.source_id)}
              >
                {t("agents.discovery.sync")}
              </Button>
            )}
          </div>
        ))}
      {previous && <PreviousResults page={previous} />}
      {page && (
        <table className="w-full table-fixed text-left [overflow-wrap:anywhere]">
          <thead>
            <tr>
              <th>{t("agents.discovery.agent")}</th>
              <th>{t("agents.discovery.source")}</th>
              <th>{t("agents.discovery.registration")}</th>
            </tr>
          </thead>
          <tbody>
            {page.rows.map((row) => (
              <tr key={identity(row)}>
                <td>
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
                    <p>{t("agents.discovery.seen", { start: row.first_seen, end: row.last_seen })}</p>
                    {row.missing_since && <p>{t("agents.discovery.since", { time: row.missing_since })}</p>}
                  </details>
                </td>
                <td>{page.sources.find((s) => s.source_id === row.source_id)?.name}</td>
                <td>{row.registration}</td>
              </tr>
            ))}
          </tbody>
        </table>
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
