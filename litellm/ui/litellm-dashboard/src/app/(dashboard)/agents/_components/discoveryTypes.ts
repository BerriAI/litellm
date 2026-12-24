// The fields the discovered view reads from the discovery API, until schema.d.ts carries them.

export type Registration = {
  readonly agents: readonly { readonly name: string; readonly version: string | null }[];
} & (
  | { readonly status: "registered" | "not_registered"; readonly reason: null }
  | { readonly status: "unknown"; readonly reason: "lookup_unavailable" | "unresolved_registration" | "stale_source" }
);

type Failure = "denied" | "throttled" | "timeout" | "invalid" | "scope" | "limit" | "crash" | "internal" | "transient";

type Stale =
  | "stopped"
  | "paused"
  | "retired"
  | "never_scanned"
  | "failed"
  | "cancelled"
  | "overdue"
  | "awaiting_resume";

export interface Source {
  readonly source_id: string;
  readonly name: string;
  readonly scope: string;
  readonly state: "active" | "paused" | "retired";
  readonly inventory_revision: number;
  readonly sync_requested: string | null;
  readonly successful_finish: string | null;
  readonly retry_after: string | null;
  readonly scanning: boolean;
  readonly stale: Stale | null;
  readonly error: Failure | null;
}

export interface Health {
  readonly sources: readonly Source[];
  readonly stopped: boolean;
}

export interface DiscoveredAgent {
  readonly source_id: string;
  readonly external_id: string;
  readonly name: string;
  readonly version: string | null;
  readonly first_seen: string;
  readonly last_seen: string;
  readonly missing_since: string | null;
  readonly registration: Registration;
}

export interface Inventory extends Health {
  readonly rows: readonly DiscoveredAgent[];
  readonly covered: number;
  readonly configured: number;
  readonly count: number;
  readonly next: string | null;
}

export type SyncQueued = { readonly eligible: string };
