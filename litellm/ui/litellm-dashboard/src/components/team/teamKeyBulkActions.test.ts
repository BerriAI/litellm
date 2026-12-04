import { describe, expect, it, vi } from "vitest";
import { applyToEachKey, buildTeamKeyUpdateFields, bulkUpdateOutcomes } from "./teamKeyBulkActions";

const inputs = { budget: "", tpm: "", rpm: "", duration: "" };

describe("buildTeamKeyUpdateFields", () => {
  it.each([
    ["0", { max_budget: 0 }],
    ["12.5", { max_budget: 12.5 }],
    ["", null],
    ["-1", null],
    ["abc", null],
  ])("maps the budget input %j to %j", (budget, expected) => {
    expect(buildTeamKeyUpdateFields("budget", { ...inputs, budget })).toEqual(expected);
  });

  it.each([
    [{ tpm: "1000", rpm: "" }, { tpm_limit: 1000 }],
    [{ tpm: "", rpm: "60" }, { rpm_limit: 60 }],
    [
      { tpm: "1000", rpm: "0" },
      { tpm_limit: 1000, rpm_limit: 0 },
    ],
    [{ tpm: "", rpm: "" }, null],
    [{ tpm: "1.5", rpm: "" }, null],
    [{ tpm: "1000", rpm: "-3" }, null],
  ])("maps the rate limit inputs %j to %j", (limits, expected) => {
    expect(buildTeamKeyUpdateFields("rateLimits", { ...inputs, ...limits })).toEqual(expected);
  });

  it.each([
    ["14d", { duration: "14d" }],
    [" 2w ", { duration: "2w" }],
    ["1mo", { duration: "1mo" }],
    ["0d", null],
    ["14", null],
    ["two weeks", null],
    ["", null],
  ])("maps the expiry input %j to %j", (duration, expected) => {
    expect(buildTeamKeyUpdateFields("expiry", { ...inputs, duration })).toEqual(expected);
  });
});

describe("bulkUpdateOutcomes", () => {
  it("reports each key as updated, failed with the server's reason, or missing from the response", () => {
    const response = {
      total_requested: 3,
      successful_updates: [{ key: "ok", key_info: {} }],
      failed_updates: [{ key: "bad", failed_reason: "Budget exceeds the team's" }],
    };
    const targets = [{ token: "ok" }, { token: "bad" }, { token: "lost" }];

    expect(bulkUpdateOutcomes(targets, response, "no result")).toEqual([
      { key: "ok", error: null },
      { key: "bad", error: "Budget exceeds the team's" },
      { key: "lost", error: "no result" },
    ]);
  });
});

describe("applyToEachKey", () => {
  it("keeps going after one key fails and reports that key's error", async () => {
    const apply = vi.fn(async (token: string) => {
      if (token === "b") throw new Error("not allowed");
    });

    const outcomes = await applyToEachKey([{ token: "a" }, { token: "b" }, { token: "c" }], apply, (error) =>
      error instanceof Error ? error.message : "unknown",
    );

    expect(apply.mock.calls.map(([token]) => token)).toEqual(["a", "b", "c"]);
    expect(outcomes).toEqual([
      { key: "a", error: null },
      { key: "b", error: "not allowed" },
      { key: "c", error: null },
    ]);
  });
});
