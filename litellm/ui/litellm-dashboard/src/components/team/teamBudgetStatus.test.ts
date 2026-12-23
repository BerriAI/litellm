import { describe, expect, it } from "vitest";

import { getTeamBudgetStatus } from "./teamBudgetStatus";

describe("getTeamBudgetStatus", () => {
  it("marks a team with no max budget as unlimited", () => {
    const expected = {
      level: "unlimited",
      spend: 42,
      maxBudget: null,
      usagePercent: null,
      remaining: null,
      overage: 0,
    };
    expect(getTeamBudgetStatus(42, null)).toEqual(expected);
  });

  it("marks a team below 85% usage as ok with remaining headroom", () => {
    const status = getTeamBudgetStatus(1200, 1500);
    expect(status.level).toBe("ok");
    expect(status.usagePercent).toBe(80);
    expect(status.remaining).toBe(300);
    expect(status.overage).toBe(0);
  });

  it("marks a team at or above 85% and below 100% as warning", () => {
    const status = getTeamBudgetStatus(1275, 1500);
    expect(status.level).toBe("warning");
    expect(status.usagePercent).toBe(85);
    expect(status.remaining).toBe(225);
    expect(status.overage).toBe(0);
  });

  it("marks a team at or above 100% as over with the exact overage", () => {
    const status = getTeamBudgetStatus(1542.8, 1500);
    expect(status.level).toBe("over");
    expect(status.usagePercent).toBeCloseTo(102.853, 2);
    expect(status.remaining).toBe(0);
    expect(status.overage).toBeCloseTo(42.8, 2);
  });

  it("treats a zero max budget as over immediately", () => {
    const status = getTeamBudgetStatus(0, 0);
    expect(status.level).toBe("over");
    expect(status.remaining).toBe(0);
    expect(status.overage).toBe(0);
  });
});
