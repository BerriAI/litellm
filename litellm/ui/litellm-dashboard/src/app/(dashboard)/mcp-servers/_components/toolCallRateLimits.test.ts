import { describe, expect, it } from "vitest";

import { getToolCallRateLimitsDraft, parseToolCallRateLimits } from "./toolCallRateLimits";

describe("tool call rate limit editing", () => {
  it("loads saved limits, preserves zero, and converts edited values to the API shape", () => {
    const saved = { per_user_rpm: 0, per_team_rpm: 100, per_tool_rpm: { search: 20, lookup: 0 } };
    const draft = getToolCallRateLimitsDraft(JSON.stringify(saved));
    expect(draft).toEqual({
      perUser: "0",
      perTeam: "100",
      tools: [
        { name: "search", rpm: "20" },
        { name: "lookup", rpm: "0" },
      ],
    });
    expect(parseToolCallRateLimits(draft)).toEqual({ kind: "ok", value: saved });
    expect(parseToolCallRateLimits({ ...draft, perUser: "", tools: [{ name: "search", rpm: "7" }] })).toEqual({
      kind: "ok",
      value: { per_team_rpm: 100, per_tool_rpm: { search: 7 } },
    });
  });

  it("clears all limits explicitly and leaves an untouched create field omitted", () => {
    expect(parseToolCallRateLimits({ perUser: "", perTeam: "", tools: [] })).toEqual({ kind: "ok", value: null });
    expect(parseToolCallRateLimits(undefined)).toEqual({ kind: "ok", value: undefined });
  });

  it.each(["-1", "1.5", "2147483648", "invalid"])("rejects invalid RPM %s at each scope", (rpm) => {
    const empty = { perUser: "", perTeam: "", tools: [] };
    expect(parseToolCallRateLimits({ ...empty, perUser: rpm })).toEqual({ kind: "invalid" });
    expect(parseToolCallRateLimits({ ...empty, perTeam: rpm })).toEqual({ kind: "invalid" });
    expect(parseToolCallRateLimits({ ...empty, tools: [{ name: "search", rpm }] })).toEqual({ kind: "invalid" });
  });

  it.each([
    { tools: [{ name: "search", rpm: "" }] },
    { tools: [{ name: " ", rpm: "10" }] },
    {
      tools: [
        { name: "search", rpm: "10" },
        { name: " search ", rpm: "20" },
      ],
    },
  ])("rejects incomplete or duplicate tool rows $tools", ({ tools }) => {
    expect(parseToolCallRateLimits({ perUser: "", perTeam: "", tools })).toEqual({ kind: "invalid" });
  });

  it("keeps partially completed rows editable without dropping their values", () => {
    const draft = { perUser: "", perTeam: "40", tools: [{ name: "", rpm: "0" }] };
    expect(getToolCallRateLimitsDraft(draft)).toEqual(draft);
  });
});
