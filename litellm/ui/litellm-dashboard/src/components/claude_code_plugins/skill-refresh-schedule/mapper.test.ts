import { describe, expect, it } from "vitest";
import { toDisplayedHours } from "./mapper";
import { refreshScheduleSchema } from "./schema";

describe("skill refresh schedule hours", () => {
  it("keeps a cleared field empty instead of falling back to the saved interval", () => {
    const saved = { scheduled: true, interval_hours: 12 };
    expect(toDisplayedHours(null, saved)).toBe("12");
    expect(toDisplayedHours("", saved)).toBe("");
    expect(toDisplayedHours("24", saved)).toBe("24");
  });

  it("accepts an untouched field and rejects typed hours the proxy would refuse", () => {
    const isValid = (typedHours: string | null) => refreshScheduleSchema.safeParse({ typedHours }).success;
    expect([null, "1", " 24 ", "168"].map(isValid)).toEqual([true, true, true, true]);
    expect(["", "0", "1.5", "169", "six"].map(isValid)).toEqual([false, false, false, false, false]);
  });
});
