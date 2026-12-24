import { describe, expect, it } from "vitest";

import {
  type Developer,
  developerName,
  developerReason,
  developerStats,
  developerSubtitle,
  developerTeams,
  lastRequest,
  statusCounts,
  visibleDevelopers,
} from "./developerRows";

const base: Developer = {
  user_id: "user-1",
  user_email: null,
  user_alias: null,
  teams: [],
  extension_version: "2.0.0",
  status: "connected",
  requests: 1,
  spend: 0,
  last_active_date: "2026-12-20",
  last_active_day_failed_requests: 0,
  last_request_at: null,
};
const developer = (overrides: Partial<Developer>): Developer => ({ ...base, ...overrides });

const ada: Developer = {
  ...base,
  user_id: "ada",
  user_alias: "Ada Lovelace",
  user_email: "ada@example.com",
  teams: [{ team_id: "team-core", team_alias: "Core" }],
  requests: 40,
};
const grace: Developer = {
  ...base,
  user_id: "grace",
  user_email: "grace@example.com",
  status: "seat_not_connected",
  teams: [{ team_id: "team-mobile", team_alias: null }],
  requests: 7,
};
const linus: Developer = {
  ...base,
  user_id: "linus",
  status: "failing",
  requests: 3,
  last_active_day_failed_requests: 3,
};
const roster = [ada, grace, linus];

describe("developer identity", () => {
  it("names a developer by alias, then email, then user id", () => {
    expect(roster.map(developerName)).toEqual(["Ada Lovelace", "grace@example.com", "linus"]);
  });

  it("shows the email under the name only when an alias is the name", () => {
    expect(roster.map(developerSubtitle)).toEqual(["ada@example.com", null, null]);
  });

  it("lists team aliases and falls back to the team id", () => {
    const both = developer({
      teams: [
        { team_id: "team-core", team_alias: "Core" },
        { team_id: "team-mobile", team_alias: null },
      ],
    });
    expect(developerTeams(both)).toBe("Core, team-mobile");
  });
});

describe("developerReason", () => {
  it("explains a failing developer with the failed count and day of their last activity", () => {
    expect(developerReason(developer({ status: "failing", last_active_day_failed_requests: 12 }))).toEqual({
      kind: "failing",
      failedRequests: 12,
      day: "2026-12-20",
    });
  });

  it("flags a missing seat and gives no reason for a connected developer", () => {
    expect(developerReason(grace)).toEqual({ kind: "seat_not_connected" });
    expect(developerReason(ada)).toBeNull();
  });
});

describe("lastRequest", () => {
  it("uses the request time when the API has one and the last active day otherwise", () => {
    expect(lastRequest(developer({ last_request_at: "2026-12-20T14:03:00Z" }))).toEqual({
      kind: "time",
      at: "2026-12-20T14:03:00Z",
    });
    expect(lastRequest(developer({ last_request_at: null }))).toEqual({ kind: "day", day: "2026-12-20" });
  });
});

describe("status counts and stats", () => {
  it("counts each status filter from the rows", () => {
    const expected = { all: 3, connected: 1, seat_not_connected: 1, failing: 1 };
    expect(statusCounts(roster)).toEqual(expected);
  });

  it("sums requests and counts seat and failing developers as needing attention", () => {
    const expected = { developers: 3, connected: 1, connectedShare: 1 / 3, needAttention: 2, requests: 50 };
    expect(developerStats(roster)).toEqual(expected);
  });

  it("reports a zero connected share when nobody used the extension", () => {
    expect(developerStats([])).toMatchObject({ developers: 0, connectedShare: 0, requests: 0 });
  });
});

describe("visibleDevelopers", () => {
  it("keeps only the selected status", () => {
    expect(visibleDevelopers(roster, "seat_not_connected", "")).toEqual([grace]);
    expect(visibleDevelopers(roster, "all", "")).toEqual(roster);
  });

  it("searches name, email, user id and team, ignoring case and surrounding spaces", () => {
    expect(visibleDevelopers(roster, "all", " LOVELACE ")).toEqual([ada]);
    expect(visibleDevelopers(roster, "all", "grace@")).toEqual([grace]);
    expect(visibleDevelopers(roster, "all", "team-mobile")).toEqual([grace]);
    expect(visibleDevelopers(roster, "all", "core")).toEqual([ada]);
    expect(visibleDevelopers(roster, "failing", "ada")).toEqual([]);
  });
});
