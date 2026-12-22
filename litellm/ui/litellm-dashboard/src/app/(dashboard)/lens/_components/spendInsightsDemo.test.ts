import { describe, expect, it } from "vitest";
import { demoInsights, demoTeamPeople } from "./spendInsightsDemo";
import { taskShares, UNLABELED } from "./spendInsightsData";

const TEXT = { routineTitle: "r", routineDetail: "rd", cacheTitle: "c", cacheDetail: "cd" };
const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);

describe("demo spend insights", () => {
  const demo = demoInsights("2026-12-22", TEXT);

  it("adds up: teams, months, and tasks plus unlabeled all equal total spend", () => {
    expect(demo.total_spend).toBe(54_050);
    expect(sum(demo.by_team.map((team) => team.spend))).toBe(demo.total_spend);
    expect(sum(demo.by_month.map((month) => month.spend))).toBe(demo.total_spend);
    const shares = taskShares(demo);
    expect(sum(shares.map((row) => row.spend))).toBeCloseTo(demo.total_spend);
    expect(shares.at(-1)).toMatchObject({ task: UNLABELED, spend: demo.total_spend - demo.labeled_spend });
  });

  it("ends the six months at the page's end date", () => {
    expect(demo.by_month.map((month) => month.month)).toEqual([
      "2026-07",
      "2026-08",
      "2026-09",
      "2026-10",
      "2026-11",
      "2026-12",
    ]);
  });

  it("has people for every team who stay within their team's spend", () => {
    for (const team of demo.by_team) {
      const people = demoTeamPeople(team.team_id);
      expect(people.length).toBeGreaterThan(0);
      expect(sum(people.map((person) => person.spend))).toBeLessThanOrEqual(team.spend + people.length);
    }
    expect(demoTeamPeople("unknown")).toEqual([]);
  });
});
