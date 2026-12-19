import { createParser, parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import type { components } from "@/lib/http/schema";
import { useEffect, useState } from "react";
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
const filters = {
  agentSource: createParser({
    parse: (value) => (isUUID(value) ? value.toLowerCase() : null),
    serialize: String,
  }).withDefault(""),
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

export function DiscoveredAgents({ token }: { token: string }) {
  const { t } = useTranslation();
  const localTime = (val: string) => t("format.timestamp", { val });
  const [{ agentSource: source, agentState: state, agentCursor: cursor }, setFilters] = useQueryStates(filters);
  const [refresh, setRefresh] = useState(0);
  const [page, setPage] = useState<InventoryPage>();
  const [selection, setSelection] = useState("");
  const [notice, setNotice] = useState("");
  const [advancing, setAdvancing] = useState(false);
  const [conflict, setConflict] = useState<string>();
  const [unknownSource, setUnknownSource] = useState<string>();
  const selectionKey = JSON.stringify([source, state, cursor, refresh]);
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
    async function load() {
      try {
        const data = await client.get<Inventory>(base + "/inventory", { accessToken: token, signal, query });
        if (!signal.aborted) {
          setPage({ ...data, source, state });
          setConflict(undefined);
          setUnknownSource(undefined);
          setNotice("");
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
        if (!signal.aborted) setAdvancing(false);
      }
    }
    void load();
    return () => controller.abort();
  }, [token, source, state, cursor, selectionKey, t, revoked]);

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

  function coverage() {
    if (!page || previous) return t("agents.discovery.loading");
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
