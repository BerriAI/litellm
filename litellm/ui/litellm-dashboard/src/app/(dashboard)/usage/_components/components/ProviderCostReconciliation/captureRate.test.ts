import { describe, expect, it } from "vitest";
import {
  dayStatus,
  defaultWindow,
  formatRate,
  isUtcDay,
  finalTotals,
  dailyChartRows,
  lastFinalDay,
  overallTotals,
  pendingDays,
  formatSignedUsd,
  gapDirection,
  type CaptureRateReport,
  toCaptureRateQuery,
} from "./captureRate";

describe("defaultWindow", () => {
  it("covers the thirty UTC days that end today, or the asked number of days", () => {
    expect(defaultWindow(new Date("2026-03-02T00:30:00Z"))).toEqual({ start: "2026-02-01", end: "2026-03-02" });
    expect(defaultWindow(new Date("2026-03-02T00:30:00Z"), 7)).toEqual({ start: "2026-02-24", end: "2026-03-02" });
  });
});

describe("isUtcDay", () => {
  it.each([
    ["2026-02-28", true],
    ["2026-02-30", false],
    ["2026-2-3", false],
    ["", false],
  ])("%s -> %s", (value, expected) => {
    expect(isUtcDay(value)).toBe(expected);
  });
});

describe("dayStatus", () => {
  it.each([
    [null, 0.9, 1.1, "no_bill"],
    [0.89, 0.9, 1.1, "below"],
    [0.9, 0.9, 1.1, "healthy"],
    [1.1, 0.9, 1.1, "healthy"],
    [1.11, 0.9, 1.1, "above"],
    [5, 0.9, null, "healthy"],
  ] as const)("rate %s with bounds %s and %s -> %s", (rate, threshold, upper, expected) => {
    expect(dayStatus(rate, threshold, upper)).toBe(expected);
  });
});

describe("formatRate", () => {
  it("shows a percentage, or a dash when nothing was billed", () => {
    expect(formatRate(0.9567)).toBe("95.7%");
    expect(formatRate(null)).toBe("-");
  });
});

describe("toCaptureRateQuery", () => {
  const valid = { start: "2026-03-01", end: "2026-03-07", threshold: 0.9, upper: null };

  it("leaves the upper bound out when it is off and sends it when set", () => {
    const expected = { start_date: "2026-03-01", end_date: "2026-03-07", threshold: 0.9 };
    expect(toCaptureRateQuery(valid)).toEqual(expected);
    expect(toCaptureRateQuery({ ...valid, upper: 1.1 })?.upper_threshold).toBe(1.1);
  });

  it.each([
    [{ start: "2026-03-08" }],
    [{ end: "not-a-day" }],
    [{ threshold: 0 }],
    [{ threshold: 1.2 }],
    [{ threshold: Number.NaN }],
    [{ upper: 1 }],
  ])("rejects %o", (override) => {
    expect(toCaptureRateQuery({ ...valid, ...override })).toBeNull();
  });
});

const report = (days: [string, number, number][]): CaptureRateReport =>
  ({
    days: days.map(([date, captured_spend, provider_spend]) => ({ date, captured_spend, provider_spend })),
  }) as CaptureRateReport;

describe("settled-day totals", () => {
  const openai = report([
    ["2026-03-01", 90, 100],
    ["2026-03-02", 50, 40],
    ["2026-03-03", 30, 5],
  ]);
  const anthropic = report([
    ["2026-03-01", 10, 10],
    ["2026-03-03", 20, 0],
  ]);
  const outcomes = [
    { provider: "openai" as const, report: openai },
    { provider: "bedrock" as const },
    { provider: "anthropic" as const, report: anthropic },
  ];

  it("counts the last settled day as today minus the settle days", () => {
    expect(lastFinalDay(new Date("2026-03-04T10:00:00Z"), 2)).toBe("2026-03-02");
  });

  it("leaves days after the last settled day out of a provider's totals", () => {
    expect(finalTotals(openai, "2026-03-02")).toMatchObject({ tracked: 140, billed: 140, rate: 1 });
    expect(finalTotals(anthropic, "2026-02-28")).toMatchObject({ billed: 0, rate: null });
  });

  it("sums the connected providers and skips the ones without a report", () => {
    expect(overallTotals(outcomes, "2026-03-02")).toMatchObject({ tracked: 150, billed: 150, difference: 0 });
  });

  it("names the unsettled days inside the window, or none when the window ends earlier", () => {
    expect(pendingDays("2026-03-01", "2026-03-04", "2026-03-02")).toEqual({
      first: "2026-03-03",
      last: "2026-03-04",
      count: 2,
    });
    expect(pendingDays("2026-03-04", "2026-03-04", "2026-03-02")).toEqual({
      first: "2026-03-04",
      last: "2026-03-04",
      count: 1,
    });
    expect(pendingDays("2026-03-01", "2026-03-02", "2026-03-02")).toBeNull();
  });

  it("builds one chart row per day with no difference for unsettled days", () => {
    expect(dailyChartRows(outcomes, "2026-03-02")).toEqual([
      { date: "2026-03-01", pending: false, openai: 90, anthropic: 10, billed: 110, difference: 10 },
      { date: "2026-03-02", pending: false, openai: 50, billed: 40, difference: -10 },
      { date: "2026-03-03", pending: true, openai: 30, anthropic: 20, billed: 5, difference: null },
    ]);
  });
});

describe("gapDirection", () => {
  it.each([
    [25, "billedMore"],
    [-5, "trackedMore"],
    [0, "none"],
    [0.004, "none"],
  ] as const)("reads a difference of %s as %s", (difference, direction) => {
    expect(gapDirection(difference)).toBe(direction);
  });
});

describe("formatSignedUsd", () => {
  it("signs the amount", () => {
    expect(formatSignedUsd(65)).toBe("+$65.00");
    expect(formatSignedUsd(-75)).toBe("-$75.00");
    expect(formatSignedUsd(0)).toBe("$0.00");
    expect(formatSignedUsd(-0.004)).toBe("$0.00");
  });
});
