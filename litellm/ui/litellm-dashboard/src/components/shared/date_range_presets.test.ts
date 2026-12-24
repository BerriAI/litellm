import moment from "moment";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { relativeTimeOptions } from "./date_range_presets";

const calendarDaysSelected = (shortLabel: string): number => {
  const { from, to } = relativeTimeOptions.find((option) => option.shortLabel === shortLabel)!.getValue();
  return moment(to).startOf("day").diff(moment(from).startOf("day"), "days") + 1;
};

describe("relativeTimeOptions", () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ["Date"] });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it.each([
    ["7d", 7, new Date(2026, 9, 13, 12)],
    ["30d", 30, new Date(2026, 9, 13, 12)],
    ["7d", 7, new Date(2027, 0, 1, 0, 30)],
    ["30d", 30, new Date(2024, 2, 1, 23, 30)],
  ])("selects %s as %i calendar days ending today at %s", (shortLabel, days, now) => {
    vi.setSystemTime(now);

    expect(calendarDaysSelected(shortLabel)).toBe(days);
    const { to } = relativeTimeOptions.find((option) => option.shortLabel === shortLabel)!.getValue();
    expect(moment(to).isSame(now, "day")).toBe(true);
  });
});
