import { expect, it } from "vitest";
import { activityBreakdown, OTHER_SERIES } from "./activitySeries";

const day = (date: string, sessions: Record<string, number>) => {
  const counts = Object.fromEntries(
    Object.entries(sessions).map(([name, count]) => [name, { sessions: count, spend: count * 2 }]),
  );
  return { date, byTask: counts, byModel: counts };
};

it("folds the smallest models into one series without losing any sessions", () => {
  const busy = { a: 9, b: 8, c: 7, d: 6, e: 5, f: 2, g: 1 };
  const days = [day("2026-12-01", busy), day("2026-12-02", { a: 1, g: 3 })];
  const { series, days: rows, total } = activityBreakdown(days, "byModel", "spend");
  expect(series.map(({ key, total: value }) => [key, value])).toEqual([
    ["a", 20],
    ["b", 16],
    ["c", 14],
    ["d", 12],
    ["e", 10],
    [OTHER_SERIES, 12],
  ]);
  expect(total).toBe(84);
  const expected = { date: "2026-12-02", a: 2, b: 0, [OTHER_SERIES]: 6 };
  expect(rows[1]).toMatchObject(expected);
});

it("gives every shown series its own color, and a task the same color whatever it appears with", () => {
  const alone = activityBreakdown([day("2026-12-01", { debugging: 1 })], "byTask", "sessions").series;
  const sessions = { data: 9, infra: 5, incident: 4, debugging: 1 };
  const mixed = activityBreakdown([day("2026-12-01", sessions)], "byTask", "sessions").series;
  expect(new Set(mixed.map(({ color }) => color)).size).toBe(4);
  expect(mixed.find(({ key }) => key === "debugging")?.color).toBe(alone[0].color);
});
