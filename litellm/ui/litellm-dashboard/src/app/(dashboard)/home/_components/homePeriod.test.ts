import { describe, expect, it } from "vitest";
import { homeDateRange, parseHomeDay } from "./homePeriod";

describe("home date filters", () => {
  it("includes exactly seven UTC dates across a month boundary", () => {
    const now = new Date("2028-02-29T22:30:00-03:00");
    expect(homeDateRange(7, null, now)).toEqual({ start: "2028-02-24", end: "2028-03-01" });
  });

  it("accepts a leap day and rejects out-of-range or nonexistent dates", () => {
    const today = "2028-03-01";
    expect(parseHomeDay("2028-02-29", today)).toBe("2028-02-29");
    expect(parseHomeDay("2027-02-29", today)).toBeNull();
    expect(parseHomeDay("2028-03-02", today)).toBeNull();
  });
});
