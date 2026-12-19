import { createParser, parseAsStringLiteral, useQueryStates } from "nuqs";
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
};

const identity = (row: Agent) => JSON.stringify([row.source_id, row.external_id]);

export function DiscoveredAgents({ token }: { token: string }) {
  const { t } = useTranslation();
  const [{ agentSource: source, agentState: state }, setFilters] = useQueryStates(filters);
  const [refresh, setRefresh] = useState(0);
  const [loaded, setPage] = useState<InventoryPage>();
  const [selection, setSelection] = useState("");
  const [notice, setNotice] = useState("");
  const [revoked, setRevoked] = useState(false);
  const page = loaded?.source === source && loaded.state === state ? loaded : undefined;

  function revoke() {
    setPage(undefined);
    setSelection("");
    setRevoked(true);
  }

  useEffect(() => {
    if (revoked) return;
    const controller = new AbortController();
    const { signal } = controller;
    const query = { state, source_id: source || undefined };
    async function load() {
      try {
        const data = await client.get<Inventory>(base + "/inventory", { accessToken: token, signal, query });
        if (!signal.aborted) {
          setPage({ ...data, source, state });
          setNotice("");
        }
      } catch (error) {
        if (signal.aborted) return;
        if (discoveryUnavailable(error) || (error instanceof ApiError && error.status === 403)) return revoke();
        setNotice(t("agents.discovery.unavailable"));
      }
    }
    void load();
    return () => controller.abort();
  }, [token, source, state, refresh, t, revoked]);

  function startOver(filter?: { agentSource: string } | { agentState: "missing" | "listed" }) {
    void setFilters({ ...filter });
    setSelection("");
    setRefresh((value) => value + 1);
  }

  function coverage() {
    if (!page) return t("agents.discovery.loading");
    return t(state === "listed" ? "agents.discovery.coverage" : "agents.discovery.missingCoverage", {
      count: page.count,
      covered: page.covered,
      total: page.configured,
    });
  }

  function sourceOptions() {
    return (
      <>
        <option value="">{t("agents.discovery.all")}</option>
        {loaded?.sources.map((s) => (
          <option value={s.source_id} key={s.source_id}>
            {s.name}
          </option>
        ))}
      </>
    );
  }

  if (revoked) return <p role="alert">{t("agents.discovery.revoked")}</p>;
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
    </section>
  );
}
