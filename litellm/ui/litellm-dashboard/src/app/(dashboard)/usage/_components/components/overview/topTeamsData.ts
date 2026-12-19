import type { DailyActivityAggregatedResponse } from "@/components/UsagePage/dailyActivityApi";

export function topTeamsData(response: DailyActivityAggregatedResponse) {
  const teams = new Map<string, { id: string; label: string; spend: number; requests: number }>();
  for (const day of response.results) {
    for (const [id, entry] of Object.entries(day.breakdown?.entities ?? {})) {
      const alias = entry.metadata?.team_alias;
      const current = teams.get(id) ?? { id, label: id, spend: 0, requests: 0 };
      if (typeof alias === "string" && alias.trim()) current.label = alias;
      current.spend += entry.metrics.spend;
      current.requests += entry.metrics.api_requests;
      teams.set(id, current);
    }
  }
  return [...teams.values()].sort((a, b) => b.spend - a.spend || a.id.localeCompare(b.id)).slice(0, 10);
}
