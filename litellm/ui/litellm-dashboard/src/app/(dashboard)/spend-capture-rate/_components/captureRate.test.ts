import { describe, expect, it } from "vitest";
import {
  captureRateStatus,
  dayStatus,
  defaultWindow,
  formatRate,
  isUtcDay,
  spendGap,
  toCaptureRateQuery,
} from "./captureRate";

describe("defaultWindow", () => {
  it("covers the seven UTC days that end yesterday", () => {
    expect(defaultWindow(new Date("2026-03-02T00:30:00Z"))).toEqual({ start: "2026-02-23", end: "2026-03-01" });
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

describe("captureRateStatus", () => {
  it.each([
    [{ capture_rate: null, below_threshold: false, above_threshold: false }, "no_bill"],
    [{ capture_rate: 0.5, below_threshold: true, above_threshold: false }, "below"],
    [{ capture_rate: 1.4, below_threshold: false, above_threshold: true }, "above"],
    [{ capture_rate: 0.97, below_threshold: false, above_threshold: false }, "healthy"],
  ] as const)("%o -> %s", (report, expected) => {
    expect(captureRateStatus(report)).toBe(expected);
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
  const valid = { provider: "bedrock" as const, start: "2026-03-01", end: "2026-03-07", threshold: 0.9, upper: null };

  it("leaves the upper bound out when it is off and sends it when set", () => {
    const expected = { provider: "bedrock", start_date: "2026-03-01", end_date: "2026-03-07", threshold: 0.9 };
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

describe("spendGap", () => {
  it("reports untracked billed dollars as an under gap", () => {
    expect(spendGap({ captured_spend: 1860, provider_spend: 1925 })).toEqual({ direction: "under", amount: "$65.00" });
  });

  it("reports tracked dollars above the bill as an over gap with a positive amount", () => {
    expect(spendGap({ captured_spend: 645, provider_spend: 570 })).toEqual({ direction: "over", amount: "$75.00" });
  });
});
