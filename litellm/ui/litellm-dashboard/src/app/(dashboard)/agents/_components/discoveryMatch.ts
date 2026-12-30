import type { DiscoveredAgent } from "./discoveryTypes";

export type Match = "matched" | "possible" | "none" | "unchecked";

export function matchOf({ registration }: DiscoveredAgent): Match {
  if (registration.status === "registered") return "matched";
  if (registration.reason === "unresolved_registration") return "possible";
  return registration.reason === "lookup_unavailable" ? "unchecked" : "none";
}

export const isUnmatched = (agent: DiscoveredAgent) => ["none", "possible"].includes(matchOf(agent));
