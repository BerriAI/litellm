import { describe, expect, it } from "vitest";
import { activityBreakdown, outcomesModel, signedPercent, spendKpis, takeaway, taskShares } from "./spendInsightsData";
import { DEMO_INSIGHTS, demoActivity, demoTeamPeople } from "./spendInsightsDemo";

const sum = (values: readonly number[]) => values.reduce((total, value) => total + value, 0);

describe("demo spend insights", () => {
  it("adds up: people to teams, teams to the company, tasks to gateway spend", () => {
    for (const team of DEMO_INSIGHTS.by_team) {
      const people = demoTeamPeople(team.team_id);
      expect(sum(people.map((person) => person.spend))).toBeCloseTo(team.spend);
      expect(sum(people.map((person) => person.sessions ?? 0))).toBe(team.sessions);
      for (const person of people) expect(sum(Object.values(person.by_task))).toBeCloseTo(person.gateway_spend ?? 0);
    }
    expect(sum(DEMO_INSIGHTS.by_team.map((team) => team.spend))).toBeCloseTo(DEMO_INSIGHTS.total_spend);
    expect(sum(DEMO_INSIGHTS.by_team.map((team) => team.sessions ?? 0))).toBe(DEMO_INSIGHTS.sessions);
    expect(sum(taskShares(DEMO_INSIGHTS).map((row) => row.spend))).toBeCloseTo(DEMO_INSIGHTS.gateway_spend ?? 0);
    expect(demoTeamPeople("unknown")).toEqual([]);
  });

  it("derives the headline ratios and changes from its own totals", () => {
    const { deltas, costPerPr, costPerMillionTokens } = outcomesModel(DEMO_INSIGHTS);
    expect(costPerPr).toBeCloseTo(76.14, 2);
    expect(costPerMillionTokens).toBeCloseTo(1.78, 2);
    expect(Object.values(deltas ?? {}).map(signedPercent)).toEqual([
      "+13.3%",
      "+20.5%",
      "+10.2%",
      "-19.0%",
      "-25.0%",
      "+2.8%",
    ]);
    const { prs, hours, costPerPr: added } = takeaway(DEMO_INSIGHTS.outcomes!);
    expect([prs, hours, added.toFixed(2)]).toEqual([22, -4, "2.07"]);
    const kpis = spendKpis(DEMO_INSIGHTS);
    expect(kpis.costPerSession).toBeCloseTo(22.32, 2);
    expect(kpis.costPerMillionTokens).toBeCloseTo(1.53, 2);
  });

  it("matches daily activity to each scope's sessions and gateway spend, by task and by model", () => {
    const scopes = [
      { days: demoActivity(null, null), row: DEMO_INSIGHTS },
      ...DEMO_INSIGHTS.by_team.flatMap((team) => [
        { days: demoActivity(team.team_id, null), row: team },
        ...demoTeamPeople(team.team_id).map((person) => ({
          days: demoActivity(team.team_id, person.user_id),
          row: person,
        })),
      ]),
    ];
    for (const { days, row } of scopes)
      for (const dimension of ["by_task", "by_model"] as const) {
        expect(activityBreakdown(days, dimension, "sessions").total).toBe(row.sessions);
        expect(activityBreakdown(days, dimension, "spend").total).toBeCloseTo(row.gateway_spend ?? 0);
      }
  });
});
