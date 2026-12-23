import { describe, expect, it } from "vitest";
import { evenTicks } from "./axisScale";

describe("evenTicks", () => {
  it.each([[[238]], [[9.88e9]], [[0.42]], [[3, 7, 5]], [[1]]])(
    "starts at zero, steps evenly, and leaves room for a label above %j",
    (values) => {
      const ticks = evenTicks(values);
      const step = ticks[1];
      expect(ticks).toHaveLength(5);
      ticks.forEach((tick, i) => expect(tick).toBeCloseTo(i * step));
      expect(ticks[4]).toBeGreaterThan(Math.max(...values));
      expect(ticks[4]).toBeLessThanOrEqual(Math.max(...values) * 2);
    },
  );

  it("uses whole steps for counts so an axis never shows half a PR", () => {
    expect(evenTicks([5], 4, true).every(Number.isInteger)).toBe(true);
  });

  it("still returns distinct ticks without data", () => {
    expect(new Set(evenTicks([])).size).toBe(5);
  });
});
