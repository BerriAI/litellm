import { afterEach, describe, expect, it, vi } from "vitest";

import {
  cacheLeakageKeysCall,
  dailyActivityAggregatedCall,
  dailyActivityExportCall,
  dailyActivityKeySearchCall,
  dailyActivityModelTopKeysCall,
  switchToWorkerUrl,
  tagListCall,
  userAgentSummaryCall,
} from "./networking";
import type { DailyActivityEntity, DailyActivityRequest } from "./UsagePage/dailyActivityApi";

const originalFetch = global.fetch;

const captureFetch = () => {
  const mockFetch = vi.fn<typeof fetch>().mockImplementation(
    async () =>
      new Response(JSON.stringify({ results: [], metadata: {}, api_keys: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
  );
  global.fetch = mockFetch;
  return mockFetch;
};

const requestedUrl = (mockFetch: ReturnType<typeof captureFetch>, callIndex = 0): URL =>
  new URL(String(mockFetch.mock.calls[callIndex][0]), "http://example.com");

const start = new Date("2025-01-05T00:00:00Z");
const end = new Date("2025-01-31T00:00:00Z");

const req = (overrides: Partial<DailyActivityRequest> = {}): DailyActivityRequest => ({
  accessToken: "sk-key",
  startTime: start,
  endTime: end,
  ...overrides,
});

afterEach(() => {
  global.fetch = originalFetch;
});

describe("dailyActivityAggregatedCall", () => {
  it.each([undefined, true, false])("sends the entity breakdown choice %s without changing defaults", async (value) => {
    const mockFetch = captureFetch();
    await dailyActivityAggregatedCall("user", req({ includeEntityBreakdown: value }));
    expect(requestedUrl(mockFetch).searchParams.get("include_entity_breakdown")).toBe(
      value === undefined ? null : String(value),
    );
  });

  it.each<[DailyActivityEntity, string]>([
    ["user", "user_id"],
    ["team", "team_ids"],
    ["tag", "tags"],
    ["organization", "organization_ids"],
    ["customer", "end_user_ids"],
    ["agent", "agent_ids"],
  ])("GETs /%s/daily/activity/aggregated with %s filters", async (entity, param) => {
    const mockFetch = captureFetch();

    await dailyActivityAggregatedCall(entity, req({ entityIds: ["e1", "e2"] }));

    const url = requestedUrl(mockFetch);
    expect(url.pathname).toBe(`/${entity}/daily/activity/aggregated`);
    const expected = entity === "user" ? "e1" : "e1,e2";
    expect(url.searchParams.get(param)).toBe(expected);
    expect(url.searchParams.get("start_date")).toBe("2025-01-05");
    expect(url.searchParams.get("end_date")).toBe("2025-01-31");
    expect(url.searchParams.has("timezone")).toBe(true);
    expect(url.searchParams.get("page")).toBe("1");
    expect(url.searchParams.has("page_size")).toBe(false);
  });

  it("omits the entity filter when no ids are given", async () => {
    const mockFetch = captureFetch();

    await dailyActivityAggregatedCall("team", req({ entityIds: null }));

    const url = requestedUrl(mockFetch);
    expect(url.searchParams.has("team_ids")).toBe(false);
    expect(url.searchParams.has("exclude_team_ids")).toBe(false);
  });

  it.each<[DailyActivityEntity, string]>([
    ["team", "exclude_team_ids"],
    ["organization", "exclude_organization_ids"],
    ["customer", "exclude_end_user_ids"],
    ["agent", "exclude_agent_ids"],
  ])("sends exclude ids comma-joined under %s", async (entity, param) => {
    const mockFetch = captureFetch();

    await dailyActivityAggregatedCall(
      entity,
      req({ entityIds: ["e1"], excludeEntityIds: ["litellm-dashboard", "other"] }),
    );

    expect(requestedUrl(mockFetch).searchParams.get(param)).toBe("litellm-dashboard,other");
  });

  it.each<[DailyActivityEntity]>([["tag"], ["user"]])("emits no exclude param for %s", async (entity) => {
    const mockFetch = captureFetch();

    await dailyActivityAggregatedCall(entity, req({ entityIds: ["e1"], excludeEntityIds: ["litellm-dashboard"] }));

    const params = [...requestedUrl(mockFetch).searchParams.keys()];
    expect(params.some((key) => key.startsWith("exclude_"))).toBe(false);
  });

  it("keeps an empty api_key as a filter rather than widening the read", async () => {
    const mockFetch = captureFetch();

    await dailyActivityAggregatedCall("user", req({ apiKey: "" }));

    expect(requestedUrl(mockFetch).searchParams.get("api_key")).toBe("");
  });

  it("fetches a single unpaginated aggregate for key detail", async () => {
    const mockFetch = captureFetch();
    await dailyActivityAggregatedCall("team", req({ apiKey: "key-detail", apiKeyLimit: 1 }));

    expect(mockFetch).toHaveBeenCalledTimes(1);
    const url = requestedUrl(mockFetch);
    expect(url.searchParams.get("api_key")).toBe("key-detail");
    expect(url.searchParams.has("page")).toBe(false);
  });

  it("uses one unpaged request and no later pages when page one exceeds the traversal limit", async () => {
    const mockFetch = captureFetch();
    const unpaged = { results: [], metadata: { total_spend: 42 } };
    const jsonResponse = (body: object) =>
      new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } });
    mockFetch
      .mockResolvedValueOnce(jsonResponse({ results: [], metadata: { page: 1, total_pages: 106, has_more: true } }))
      .mockResolvedValueOnce(jsonResponse(unpaged));

    await expect(
      dailyActivityAggregatedCall("user", req({ endTime: new Date("2028-01-31T00:00:00Z") })),
    ).resolves.toEqual(unpaged);

    expect(mockFetch).toHaveBeenCalledTimes(2);
    const first = requestedUrl(mockFetch);
    const fallback = requestedUrl(mockFetch, 1);
    expect(first.searchParams.get("page")).toBe("1");
    first.searchParams.delete("page");
    expect(fallback.href).toBe(first.href);
  });

  it("does not send a continuation request after switching API bases", async () => {
    const mockFetch = captureFetch();
    const firstBase = "https://first-worker.example";
    switchToWorkerUrl(firstBase);
    mockFetch.mockImplementationOnce(async () => {
      switchToWorkerUrl("https://second-worker.example");
      return new Response(JSON.stringify({ results: [], metadata: { page: 1, total_pages: 2, has_more: true } }));
    });

    try {
      await expect(dailyActivityAggregatedCall("user", req())).rejects.toThrow(
        "The API base changed while loading daily activity. Please retry.",
      );
      expect(mockFetch).toHaveBeenCalledTimes(1);
      expect(requestedUrl(mockFetch).origin).toBe(firstBase);
    } finally {
      switchToWorkerUrl(null);
    }
  });

  it("omits api_key entirely when none is given", async () => {
    const mockFetch = captureFetch();

    await dailyActivityAggregatedCall("user", req({ apiKey: null }));

    expect(requestedUrl(mockFetch).searchParams.has("api_key")).toBe(false);
  });

  it("sends include_current_utc_day only when set", async () => {
    const mockFetch = captureFetch();

    await dailyActivityAggregatedCall("user", req({ includeCurrentUtcDay: true }));

    expect(requestedUrl(mockFetch).searchParams.get("include_current_utc_day")).toBe("true");
  });

  it("sends api_key_limit only when provided", async () => {
    const mockFetch = captureFetch();

    await dailyActivityAggregatedCall("user", req());
    await dailyActivityAggregatedCall("user", req({ apiKeyLimit: 250 }));

    expect(requestedUrl(mockFetch, 0).searchParams.has("api_key_limit")).toBe(false);
    expect(requestedUrl(mockFetch, 1).searchParams.get("api_key_limit")).toBe("250");
  });

  it("caps the entities it asks for on the tag view only", async () => {
    const mockFetch = captureFetch();

    await dailyActivityAggregatedCall("tag", req());
    await dailyActivityAggregatedCall("team", req());

    expect(requestedUrl(mockFetch, 0).searchParams.get("entity_limit")).toBe("1000");
    expect(requestedUrl(mockFetch, 1).searchParams.has("entity_limit")).toBe(false);
  });
});

describe("tag reads", () => {
  it.each([
    ["the tag list with dates", () => tagListCall("token", start, end), "/tag/list"],
    ["the tag list without dates", () => tagListCall("token"), "/tag/list"],
    ["the tag summary", () => userAgentSummaryCall("token", start, end), "/tag/summary"],
  ])("caps %s at 1000 tags", async (_name, read, path) => {
    const mockFetch = captureFetch();

    await read();

    const url = requestedUrl(mockFetch);
    expect(url.pathname).toBe(path);
    expect(url.searchParams.get("limit")).toBe("1000");
  });
});

describe("dailyActivityKeySearchCall", () => {
  it("GETs the search route with the search term", async () => {
    const mockFetch = captureFetch();

    await dailyActivityKeySearchCall("team", req({ entityIds: ["t1"] }), "alice");

    const url = requestedUrl(mockFetch);
    expect(url.pathname).toBe("/team/daily/activity/aggregated/search");
    expect(url.searchParams.get("search")).toBe("alice");
    expect(url.searchParams.get("team_ids")).toBe("t1");
    expect(url.searchParams.has("limit")).toBe(false);
  });

  it("sends the optional limit", async () => {
    const mockFetch = captureFetch();

    await dailyActivityKeySearchCall("team", req(), "alice", 50);

    expect(requestedUrl(mockFetch).searchParams.get("limit")).toBe("50");
  });
});

describe("dailyActivityModelTopKeysCall", () => {
  it("GETs model_top_keys with model_group and by_model_group", async () => {
    const mockFetch = captureFetch();

    await dailyActivityModelTopKeysCall("user", req(), "gpt-4o", true);

    const url = requestedUrl(mockFetch);
    expect(url.pathname).toBe("/user/daily/activity/aggregated/model_top_keys");
    expect(url.searchParams.get("model_group")).toBe("gpt-4o");
    expect(url.searchParams.get("by_model_group")).toBe("true");
    expect(url.searchParams.has("limit")).toBe(false);
  });

  it("sends by_model_group=false for the models view", async () => {
    const mockFetch = captureFetch();

    await dailyActivityModelTopKeysCall("user", req(), "gpt-4o", false);

    expect(requestedUrl(mockFetch).searchParams.get("by_model_group")).toBe("false");
  });

  it("sends the optional limit", async () => {
    const mockFetch = captureFetch();

    await dailyActivityModelTopKeysCall("user", req(), "gpt-4o", true, 25);

    expect(requestedUrl(mockFetch).searchParams.get("limit")).toBe("25");
  });
});

describe("dailyActivityExportCall", () => {
  it("GETs the export route with export_type and format", async () => {
    const mockFetch = captureFetch();

    await dailyActivityExportCall("organization", req({ entityIds: ["o1"] }), "daily_with_keys", { format: "csv" });

    const url = requestedUrl(mockFetch);
    expect(url.pathname).toBe("/organization/daily/activity/export");
    expect(url.searchParams.get("export_type")).toBe("daily_with_keys");
    expect(url.searchParams.get("format")).toBe("csv");
    expect(url.searchParams.get("organization_ids")).toBe("o1");
    expect(url.searchParams.has("include_metadata")).toBe(false);
  });

  it("sends include_metadata=true only when metadata is requested", async () => {
    const mockFetch = captureFetch();

    await dailyActivityExportCall("organization", req({ entityIds: ["o1"] }), "daily_with_keys", {
      format: "csv",
      includeMetadata: true,
    });

    expect(requestedUrl(mockFetch).searchParams.get("include_metadata")).toBe("true");
  });
});

describe("cacheLeakageKeysCall", () => {
  it("GETs the user cache_leakage_keys route with the user scope", async () => {
    const mockFetch = captureFetch();

    await cacheLeakageKeysCall(req({ entityIds: ["u1"], apiKey: "hash-1", includeCurrentUtcDay: true }));

    const url = requestedUrl(mockFetch);
    expect(url.pathname).toBe("/user/daily/activity/aggregated/cache_leakage_keys");
    expect(url.searchParams.get("user_id")).toBe("u1");
    expect(url.searchParams.get("api_key")).toBe("hash-1");
    expect(url.searchParams.get("include_current_utc_day")).toBe("true");
    expect(url.searchParams.has("limit")).toBe(false);
  });

  it("sends the optional limit", async () => {
    const mockFetch = captureFetch();

    await cacheLeakageKeysCall(req(), 75);

    expect(requestedUrl(mockFetch).searchParams.get("limit")).toBe("75");
  });
});
