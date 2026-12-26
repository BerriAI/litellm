import type { components } from "@/lib/http/schema";

export type Developer = components["schemas"]["VSCodeCopilotDeveloper"];
export type DeveloperStatus = components["schemas"]["DeveloperStatus"];

export const STATUS_FILTERS = ["all", "connected", "seat_not_connected", "failing"] as const;
export type StatusFilter = (typeof STATUS_FILTERS)[number];

type DeveloperReason =
  | { readonly kind: "failing"; readonly failedRequests: number; readonly day: string }
  | { readonly kind: "seat_not_connected" };

type LastRequest = { readonly kind: "time"; readonly at: string } | { readonly kind: "day"; readonly day: string };

export const developerName = (developer: Developer): string =>
  developer.user_alias || developer.user_email || developer.user_id;

export const developerSubtitle = (developer: Developer): string | null =>
  developer.user_alias ? developer.user_email ?? null : null;

export const developerTeams = (developer: Developer): string =>
  developer.teams.map((team) => team.team_alias || team.team_id).join(", ");

export const developerReason = (developer: Developer): DeveloperReason | null => {
  switch (developer.status) {
    case "failing":
      return {
        kind: "failing",
        failedRequests: developer.last_active_day_failed_requests,
        day: developer.last_active_date,
      };
    case "seat_not_connected":
      return { kind: "seat_not_connected" };
    case "connected":
      return null;
  }
};

export const lastRequest = (developer: Developer): LastRequest =>
  developer.last_request_at
    ? { kind: "time", at: developer.last_request_at }
    : { kind: "day", day: developer.last_active_date };

const countWithStatus = (developers: readonly Developer[], status: DeveloperStatus): number =>
  developers.filter((developer) => developer.status === status).length;

export const statusCounts = (developers: readonly Developer[]): Readonly<Record<StatusFilter, number>> => ({
  all: developers.length,
  connected: countWithStatus(developers, "connected"),
  seat_not_connected: countWithStatus(developers, "seat_not_connected"),
  failing: countWithStatus(developers, "failing"),
});

export const developerStats = (developers: readonly Developer[]) => {
  const counts = statusCounts(developers);
  return {
    developers: counts.all,
    connected: counts.connected,
    connectedShare: counts.all > 0 ? counts.connected / counts.all : 0,
    needAttention: counts.seat_not_connected + counts.failing,
    requests: developers.reduce((sum, developer) => sum + developer.requests, 0),
  };
};

const searchText = (developer: Developer): string =>
  [developerName(developer), developer.user_email, developer.user_id, developerTeams(developer)]
    .filter(Boolean)
    .join(" ")
    .toLowerCase();

export const visibleDevelopers = (
  developers: readonly Developer[],
  filter: StatusFilter,
  search: string,
): readonly Developer[] => {
  const query = search.trim().toLowerCase();
  const matchesFilter = (developer: Developer) => filter === "all" || developer.status === filter;
  const matchesQuery = (developer: Developer) => query === "" || searchText(developer).includes(query);
  return developers.filter((developer) => matchesFilter(developer) && matchesQuery(developer));
};
