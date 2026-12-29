import { describe, expect, it } from "vitest";
import {
  EMPTY_DAILY_ACTIVITY_METADATA,
  type DailyActivityAggregatedResponse,
} from "@/components/UsagePage/dailyActivityApi";
import { topTeamsData } from "./topTeamsData";

function day(date: string, id: string, spend: number, alias?: string) {
  const metrics = {
    spend,
    api_requests: 2,
    total_tokens: 10,
    prompt_tokens: 5,
    completion_tokens: 5,
    successful_requests: 2,
    failed_requests: 0,
    cache_read_input_tokens: 0,
    cache_creation_input_tokens: 0,
  };
  return { date, metrics, breakdown: { entities: { [id]: { metrics, metadata: { team_alias: alias } } } } };
}

describe("topTeamsData", () => {
  it("combines all days by team identity, preserves aliases, and ranks the period spend", () => {
    const response: DailyActivityAggregatedResponse = {
      metadata: EMPTY_DAILY_ACTIVITY_METADATA,
      results: [
        day("2026-01-01", "research", 4),
        day("2026-01-02", "research", 8, "Research"),
        day("2026-01-02", "support", 10, "Support"),
      ],
    };
    expect(topTeamsData(response)).toEqual([
      { id: "research", label: "Research", spend: 12, requests: 4 },
      { id: "support", label: "Support", spend: 10, requests: 2 },
    ]);
  });

  it("keeps teams with identical aliases separate and falls back to identity when an alias is blank", () => {
    const response: DailyActivityAggregatedResponse = {
      metadata: EMPTY_DAILY_ACTIVITY_METADATA,
      results: [
        day("2026-01-01", "one", 4, "Same"),
        day("2026-01-01", "two", 4, "Same"),
        day("2026-01-01", "three", 0, " "),
      ],
    };
    expect(topTeamsData(response)).toEqual([
      { id: "one", label: "Same", spend: 4, requests: 2 },
      { id: "two", label: "Same", spend: 4, requests: 2 },
      { id: "three", label: "three", spend: 0, requests: 2 },
    ]);
  });
});
