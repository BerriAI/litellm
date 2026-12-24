import { ApiError } from "@/lib/http/client";

const known = [
  "invalid_input",
  "unknown_source",
  "scanning_stopped",
  "source_inactive",
  "source_changed",
  "inventory_changed",
  "unavailable",
] as const;

export type Refusal = (typeof known)[number];

export type SyncResult = { after: number } & ({ eligible: string } | { refused: Refusal });

export function refusal(error: unknown): Refusal | "access_lost" {
  if (!(error instanceof ApiError)) return "unavailable";
  const code = (error.body as { detail?: { code?: unknown } } | null)?.detail?.code;
  // A 404 without a code means the discovery routes are gone.
  const gone = error.status === 404 && typeof code !== "string";
  if (error.status === 401 || error.status === 403 || gone) return "access_lost";
  return known.find((value) => value === code) ?? "unavailable";
}
