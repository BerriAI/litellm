import { describe, expect, it } from "vitest";
import { chartPeriods, monthLabels, previousPeriod, trailingMonths } from "./periods";

describe("previousPeriod", () => {
  it.each([
    ["the same days last month", ["2026-12-01", "2026-12-16"], ["2026-11-01", "2026-11-16"]],
    ["the year before in January", ["2026-01-05", "2026-01-09"], ["2025-12-05", "2025-12-09"]],
    ["an equal window when last month is too short", ["2026-03-01", "2026-03-31"], ["2026-01-29", "2026-02-28"]],
    ["an equal window across months", ["2026-11-20", "2026-12-09"], ["2026-10-31", "2026-11-19"]],
  ])("compares with %s", (_, [start, end], [previousStart, previousEnd]) => {
    expect(previousPeriod({ start, end })).toEqual({ start: previousStart, end: previousEnd });
  });
});

describe("chartPeriods", () => {
  it("shows the same days of the last six months for a range inside one month", () => {
    const periods = chartPeriods({ start: "2026-03-05", end: "2026-03-31" });
    expect(periods.map(({ month }) => month)).toEqual([
      "2025-10",
      "2025-11",
      "2025-12",
      "2026-01",
      "2026-02",
      "2026-03",
    ]);
    expect(periods[4].period).toEqual({ start: "2026-02-05", end: "2026-02-28" });
  });

  it("cuts the first and last month to the range when it spans months", () => {
    expect(chartPeriods({ start: "2026-10-20", end: "2026-12-05" }).map(({ period }) => period)).toEqual([
      { start: "2026-10-20", end: "2026-10-31" },
      { start: "2026-11-01", end: "2026-11-30" },
      { start: "2026-12-01", end: "2026-12-05" },
    ]);
  });
});

it("counts the current month as one of the trailing months", () => {
  expect(trailingMonths("2026-02-10", 6)).toEqual({ start: "2025-09-01", end: "2026-02-10" });
});

it("tells apart the same month of two years once the chart spans more than twelve months", () => {
  const months = chartPeriods({ start: "2025-11-10", end: "2026-12-16" }).map(({ month }) => month);
  expect(new Set(monthLabels(months, "en")).size).toBe(14);
  expect(monthLabels(["2026-11", "2026-12"], "en")).toEqual(["Nov", "Dec"]);
});
