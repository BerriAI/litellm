import { createParser, parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { useCallback, useEffect, useRef, useState } from "react";
import { validate as isUUID } from "uuid";
import { getGlobalLitellmHeaderName, getProxyBaseUrl } from "@/components/networking";
import { createApiClient } from "@/lib/http/client";
import { refusal, type Refusal, type SyncResult } from "./discoveryRefusal";
import type { Health, Inventory, SyncQueued } from "./discoveryTypes";

export const client = createApiClient({
  getBaseUrl: () => getProxyBaseUrl(),
  getAuthHeaderName: () => getGlobalLitellmHeaderName(),
});
export const base = "/v1/agents/discovery";

export type InventoryPage = Inventory & { source: string; state: "listed" | "missing" };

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

/** A sync confirmation stays until a read started after it shows the request left the queue. */
function useSyncRequests(token: string, onAccessLost: () => void) {
  const reads = useRef(0);
  const [results, setResults] = useState<Readonly<Record<string, SyncResult>>>({});
  const [busy, setBusy] = useState(false);

  /** Call before sending a read, then hand its answer to the returned function. */
  const beginRead = useCallback(() => {
    const read = ++reads.current;
    return ({ sources, stopped }: Health) => {
      const queued = new Set(sources.filter((s) => !stopped && s.sync_requested).map((s) => s.source_id));
      setResults((old) =>
        Object.fromEntries(
          Object.entries(old).filter(
            ([id, result]) => read <= result.after || ("eligible" in result && queued.has(id)),
          ),
        ),
      );
    };
  }, []);

  async function sync(id: string) {
    setBusy(true);
    const report = (result: { eligible: string } | { refused: Refusal }) => {
      const after = reads.current;
      setResults((old) => ({ ...old, [id]: { ...result, after } }));
    };
    try {
      const data = await client.post<SyncQueued>(base + "/sources/" + id + "/sync", { accessToken: token });
      report({ eligible: data.eligible });
    } catch (error) {
      const refused = refusal(error);
      if (refused === "access_lost") return onAccessLost();
      report({ refused });
    } finally {
      setBusy(false);
    }
  }

  return {
    beginRead,
    sync,
    syncResult: (id: string) => results[id],
    syncPending: (id: string) => busy || (results[id] !== undefined && "eligible" in results[id]),
  };
}

export function useDiscovery(token: string) {
  const [{ agentSource: source, agentState: state, agentCursor: cursor }, setFilters] = useQueryStates(filters);
  const [refresh, setRefresh] = useState(0);
  const [page, setPage] = useState<InventoryPage>();
  const [notice, setNotice] = useState<Refusal>();
  const [advancing, setAdvancing] = useState(false);
  const [conflict, setConflict] = useState<string>();
  const [unknownSource, setUnknownSource] = useState<string>();
  const [revoked, setRevoked] = useState(false);
  const refusals = useRef(0);
  const reading = useRef<AbortController>(undefined);
  const selectionKey = JSON.stringify([source, state, cursor, refresh]);
  const healthOnly = conflict === selectionKey;

  const revoke = useCallback(() => {
    refusals.current += 1;
    setPage(undefined);
    setConflict(undefined);
    setRevoked(true);
  }, []);
  const { beginRead, ...syncRequests } = useSyncRequests(token, revoke);

  // Polls go on while access is refused, since a proxy that cannot reach its database answers that way too.
  // A change of `revoked` restarts this effect, so the next read asks for the whole inventory.
  useEffect(() => {
    const controller = new AbortController();
    reading.current = controller;
    const { signal } = controller;
    const query = { state, source_id: source || undefined, cursor: cursor || undefined };
    let loading = false;
    let shown = "";
    let readAt = 0;
    async function refreshHealth(observe: (health: Health) => void) {
      const health = await client.get<Health>(base + "/sources", { accessToken: token, signal });
      if (signal.aborted) return true;
      if (!healthOnly && version(health) !== shown) return false;
      observe(health);
      setPage((old) => old && { ...old, ...health });
      setNotice(healthOnly ? "inventory_changed" : undefined);
      return true;
    }
    async function load(poll = false) {
      if (loading || signal.aborted) return;
      loading = true;
      // A read sent before access was refused must not undo the refusal.
      const sent = refusals.current;
      const outdated = () => signal.aborted || refusals.current !== sent;
      try {
        const observe = beginRead();
        const readRecently = shown && Date.now() - readAt < 60000;
        const healthFirst = healthOnly || (poll && readRecently);
        const inventoryCurrent = healthFirst && (await refreshHealth(observe));
        if (inventoryCurrent) return;
        const data = await client.get<Inventory>(base + "/inventory", { accessToken: token, signal, query });
        if (!outdated()) {
          shown = version(data);
          readAt = Date.now();
          setPage({ ...data, source, state });
          setConflict(undefined);
          setUnknownSource(undefined);
          setNotice(undefined);
          setRevoked(false);
          observe(data);
        }
      } catch (error) {
        if (outdated()) return;
        const refused = refusal(error);
        if (refused === "access_lost") return revoke();
        // Any other refusal the proxy names shows access is back, and the user needs Refresh to get past it.
        if (refused !== "unavailable") setRevoked(false);
        if (refused === "unknown_source" && source) setUnknownSource(source);
        if (refused === "inventory_changed") setConflict(selectionKey);
        setNotice(refused);
      } finally {
        loading = false;
        if (!signal.aborted) setAdvancing(false);
      }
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
  }, [token, source, state, cursor, selectionKey, healthOnly, revoked, revoke, beginRead]);

  function startOver(filter?: { agentSource: string } | { agentState: "missing" | "listed" }) {
    void setFilters({ ...(source === unknownSource ? { agentSource: null } : {}), ...filter, agentCursor: null });
    setRefresh((value) => value + 1);
  }

  function nextPage() {
    setAdvancing(true);
    if (cursor === page?.next) {
      setRefresh((value) => value + 1);
    } else {
      void setFilters({ agentCursor: page?.next ?? null });
    }
  }

  function changed(change?: (old: Health) => Partial<Health>) {
    // A read sent before the change must not undo it.
    reading.current?.abort();
    if (change) setPage((old) => old && { ...old, ...change(old) });
    setRefresh((value) => value + 1);
  }

  const previous = page && (page.source !== source || page.state !== state) ? page : undefined;

  return {
    source,
    state,
    cursor,
    page,
    previous,
    notice,
    revoked,
    advancing,
    // Cleared only when a new page arrives, so it covers every row read before the conflict.
    conflicted: conflict !== undefined,
    restartRequired: Boolean(previous || conflict || source === unknownSource),
    startOver,
    nextPage,
    changed,
    accessLost: revoke,
    ...syncRequests,
  };
}
