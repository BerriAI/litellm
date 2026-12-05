import { describe, expect, it } from "vitest";

import { projectRunRate, runRateWindow } from "./runRate";

const window = { start: "2024-01-13", end: "2024-04-11" };

describe("request run rate", () => {
  it("uses the 90 complete UTC days before today across a leap day", () => {
    expect(runRateWindow(new Date("2024-04-12T00:30:00Z"))).toEqual(window);
  });

  it("uses all 90 days when the first day has history and excludes records outside the window", () => {
    const rows = [
      { date: "2024-04-11", successful_requests: 40, failed_requests: 0 },
      { date: "2024-01-12", successful_requests: 9_000, failed_requests: 0 },
      { date: "2024-01-13", successful_requests: 840, failed_requests: 20 },
      { date: "2024-04-12", successful_requests: 9_000, failed_requests: 0 },
    ];

    const expected = { days: 90, total: 900, dailyAverage: 10, annualRequests: 3650 };
    expect(projectRunRate(rows, window, true)).toEqual(expected);
  });

  it("uses all 90 days if activity predates the window even when its first days are idle", () => {
    const rows = [{ date: "2024-04-09", successful_requests: 80, failed_requests: 10 }];

    const expected = {
      days: 90,
      total: 90,
      dailyAverage: 1,
      annualRequests: 365,
    };
    expect(projectRunRate(rows, window, true)).toEqual(expected);
  });

  it("counts missing dates after the first record as zero and projects from the shorter period", () => {
    const rows = [
      { date: "2024-04-09", successful_requests: 5, failed_requests: 0 },
      { date: "2024-04-07", successful_requests: 2, failed_requests: 0 },
    ];

    const expected = { days: 5, total: 7, dailyAverage: 1.4, annualRequests: 511 };
    expect(projectRunRate(rows, window, false)).toEqual(expected);
  });

  it("does not estimate annual volume without any records in the window", () => {
    expect(projectRunRate([], window, false)).toBeNull();
  });

  it("projects zero when the full window was idle but earlier requests exist", () => {
    const expected = {
      days: 90,
      total: 0,
      dailyAverage: 0,
      annualRequests: 0,
    };
    expect(projectRunRate([], window, true)).toEqual(expected);
  });
});
