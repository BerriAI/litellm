import { useCallback, useEffect, useRef, useState } from "react";
import { getGlobalLitellmHeaderName, getProxyBaseUrl } from "@/components/networking";
import { createApiClient } from "@/lib/http/client";
import { refusal, type Refusal, type SyncResult } from "./discoveryRefusal";
import type { DiscoveredAgent, Health, Inventory, Source, SyncQueued } from "./discoveryTypes";

export const client = createApiClient({
  getBaseUrl: () => getProxyBaseUrl(),
  getAuthHeaderName: () => getGlobalLitellmHeaderName(),
});
export const base = "/v1/agents/discovery";

const POLL_MS = 10000;
const BUSY_POLL_MS = 2000;
/** Registrations can change without the inventory changing. */
const REREAD_MS = 60000;
const RESTARTS = 5;

export type ListState = "listed" | "missing";

type Lists = Partial<Record<ListState, readonly DiscoveredAgent[]>>;

interface Read {
  version: string;
  at: number;
}

// The inventory can change only when one of these does.
const versionOf = ({ sources, stopped }: Health) =>
  JSON.stringify([
    stopped,
    sources.map((s) => [s.source_id, s.state, s.inventory_revision, s.stale, s.successful_finish]),
  ]);

/** A sync stays requested until a read started after it shows that a check has started since the click. */
function useSyncRequests(token: string, onAccessLost: () => void) {
  const reads = useRef(0);
  const [results, setResults] = useState<Readonly<Record<string, SyncResult>>>({});
  const [sending, setSending] = useState<ReadonlySet<string>>(new Set());

  /** Call before sending a read, then hand its answer to the returned function. */
  const beginRead = useCallback(() => {
    const read = ++reads.current;
    return ({ sources }: Health) => {
      const byId = new Map(sources.map((s) => [s.source_id, s]));
      // A check asked for starts no earlier than `eligible`. A stopped or inactive source has none.
      const queued = (id: string, eligible: string) => {
        const source = byId.get(id);
        if (!source?.eligible) return false;
        return !source.attempted || Date.parse(source.attempted) < Date.parse(eligible);
      };
      setResults((old) =>
        Object.fromEntries(
          Object.entries(old).filter(
            ([id, result]) => read <= result.after || ("eligible" in result && queued(id, result.eligible)),
          ),
        ),
      );
    };
  }, []);

  async function sync(id: string) {
    setSending((old) => new Set([...old, id]));
    const report = (result: { eligible: string } | { refused: Refusal }) => {
      const after = reads.current;
      setResults((old) => ({ ...old, [id]: { ...result, after } }));
      return result;
    };
    try {
      const data = await client.post<SyncQueued>(base + "/sources/" + id + "/sync", { accessToken: token });
      return report({ eligible: data.eligible });
    } catch (error) {
      const refused = refusal(error);
      if (refused === "access_lost") return onAccessLost();
      return report({ refused });
    } finally {
      setSending((old) => new Set([...old].filter((other) => other !== id)));
    }
  }

  return {
    beginRead,
    sync,
    sending,
    results,
  };
}

/**
 * The whole inventory of one token. A list appears only once its last page has arrived and stays until a newer whole one
 * replaces it, a write wins over an older read, and a lost permission clears everything while polling goes on.
 */
export function useDiscovery(token: string, removed: boolean) {
  const [health, setHealth] = useState<Health>();
  const [lists, setLists] = useState<Lists>({});
  const [failed, setFailed] = useState(false);
  const [revoked, setRevoked] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  const [refresh, setRefresh] = useState(0);
  const refusals = useRef(0);
  const reading = useRef<AbortController>(undefined);
  const complete = useRef<Partial<Record<ListState, Read>>>({});
  const hurry = useRef(false);

  const revoke = useCallback(() => {
    refusals.current += 1;
    complete.current = {};
    setHealth(undefined);
    setLists({});
    setRevoked(true);
  }, []);
  const { beginRead, ...syncRequests } = useSyncRequests(token, revoke);

  // Polls go on while access is refused, since a proxy that cannot reach its database answers that way too.
  useEffect(() => {
    const controller = new AbortController();
    reading.current = controller;
    const { signal } = controller;
    const wanted: readonly ListState[] = removed ? ["listed", "missing"] : ["listed"];
    let loading = false;
    let polledAt = 0;
    // A read sent before access was refused must not undo the refusal.
    let sent = refusals.current;
    const outdated = () => signal.aborted || refusals.current !== sent;

    function observed(data: Health, observe: (health: Health) => void) {
      setHealth({ sources: data.sources, stopped: data.stopped });
      setNow(Date.now());
      setRevoked(false);
      observe(data);
    }

    async function readAll(state: ListState) {
      for (let attempt = 0; attempt < RESTARTS; attempt++) {
        const rows: DiscoveredAgent[] = [];
        let cursor: string | undefined;
        try {
          do {
            const observe = beginRead();
            const query = { state, cursor };
            const data = await client.get<Inventory>(base + "/inventory", { accessToken: token, signal, query });
            if (outdated()) return;
            rows.push(...data.rows);
            cursor = data.next ?? undefined;
            observed(data, observe);
            if (!cursor) {
              setLists((old) => ({ ...old, [state]: rows }));
              complete.current[state] = { version: versionOf(data), at: Date.now() };
            }
          } while (cursor);
          return;
        } catch (error) {
          if (refusal(error) !== "inventory_changed" || attempt === RESTARTS - 1) throw error;
        }
      }
    }

    async function load(poll: boolean) {
      if (loading || signal.aborted) return;
      loading = true;
      polledAt = Date.now();
      sent = refusals.current;
      try {
        let version: string | undefined;
        if (poll) {
          const observe = beginRead();
          const data = await client.get<Health>(base + "/sources", { accessToken: token, signal });
          if (outdated()) return;
          observed(data, observe);
          version = versionOf(data);
        }
        for (const state of wanted) {
          const last = complete.current[state];
          const current = last && version === last.version && Date.now() - last.at < REREAD_MS;
          if (!current) await readAll(state);
        }
        if (!outdated()) setFailed(false);
      } catch (error) {
        if (outdated()) return;
        const refused = refusal(error);
        if (refused === "access_lost") return revoke();
        setRevoked(false);
        setFailed(true);
      } finally {
        loading = false;
      }
    }

    void load(false);
    function poll() {
      if (!document.hidden && Date.now() - polledAt >= (hurry.current ? BUSY_POLL_MS : POLL_MS)) void load(true);
    }
    const timer = setInterval(poll, BUSY_POLL_MS);
    document.addEventListener("visibilitychange", poll);
    return () => {
      document.removeEventListener("visibilitychange", poll);
      controller.abort();
      clearInterval(timer);
    };
  }, [token, removed, refresh, revoke, beginRead]);

  /** A scan is running, or one was asked for and is due now. */
  const isSyncing = (source: Source) => {
    const result = syncRequests.results[source.source_id];
    const due = result && "eligible" in result && Date.parse(result.eligible) - now < 30000;
    return source.scanning || syncRequests.sending.has(source.source_id) || Boolean(due);
  };
  const scanning = health?.sources.some(isSyncing) ?? false;
  useEffect(() => {
    hurry.current = scanning;
  }, [scanning]);

  function changed(change?: (old: Health) => Partial<Health>) {
    // A read sent before the change must not undo it.
    reading.current?.abort();
    setFailed(false);
    if (change) setHealth((old) => old && { ...old, ...change(old) });
    // A write can change what the rows show without moving the inventory, so read it again.
    complete.current = Object.fromEntries(
      Object.entries(complete.current).map(([state, read]) => [state, { ...read, at: 0 }]),
    );
    setRefresh((value) => value + 1);
  }

  return {
    health,
    listed: lists.listed,
    missing: lists.missing,
    now,
    failed,
    revoked,
    isSyncing,
    scanning,
    syncResult: (id: string) => syncRequests.results[id],
    sync: syncRequests.sync,
    changed,
    accessLost: revoke,
  };
}

export type Discovery = ReturnType<typeof useDiscovery>;
