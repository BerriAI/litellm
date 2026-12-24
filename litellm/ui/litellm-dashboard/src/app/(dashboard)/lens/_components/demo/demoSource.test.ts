import { describe, expect, it } from "vitest";
import { NO_FACETS } from "../insightsFilters";
import {
  FACETS,
  type Facet,
  type FacetFilters,
  type InsightsReport,
  type Measure,
  type Period,
} from "../insightsTypes";
import { createDemoSource, DEMO_FACET_OPTIONS } from "./demoSource";

const facets = (values: Partial<FacetFilters>): FacetFilters => ({ ...NO_FACETS, ...values });
const report = (values: Partial<FacetFilters> = {}, period: Period | null = null): InsightsReport =>
  createDemoSource(facets(values), period).report;
const sum = (values: readonly number[]) => values.reduce((total, value) => total + value, 0);
const valueOf = (measure: Measure | undefined) => (measure?.kind === "value" ? measure.value : null);
const change = (measure: Measure | undefined) =>
  measure?.kind === "value" && measure.previous ? ((measure.value / measure.previous - 1) * 100).toFixed(1) : null;

describe("unfiltered demo", () => {
  const { outcomes, company, teams } = report();

  it("matches the approved Engineering outcomes design", () => {
    expect(valueOf(outcomes?.spend)).toBeCloseTo(18_122.11);
    expect(valueOf(outcomes?.tokens)).toBe(9_880_000_000);
    expect(valueOf(outcomes?.costPerMillionTokens)).toBeCloseTo(1.78, 2);
    expect(valueOf(outcomes?.costPerPr)).toBeCloseTo(76.14, 2);
    expect([outcomes?.mergedPrs, outcomes?.cycleHours, outcomes?.defects].map(valueOf)).toEqual([238, 17, 6]);
    const compared = [outcomes?.spend, outcomes?.tokens, outcomes?.mergedPrs, outcomes?.cycleHours];
    expect([...compared, outcomes?.defects, outcomes?.costPerPr].map(change)).toEqual([
      "13.3",
      "20.5",
      "10.2",
      "-19.0",
      "-25.0",
      "2.8",
    ]);
    expect(outcomes?.months.map(({ mergedPrs }) => mergedPrs)).toEqual([168, 180, 177, 202, 216, 238]);
  });

  it("matches the approved spend by task, delivery health, and cache design", () => {
    expect(outcomes?.tasks.map(({ task, spend }) => [task, Math.round(spend)])).toEqual([
      ["code_review", 6191],
      ["debugging", 4924],
      ["feature", 4095],
      ["testing", 2357],
    ]);
    expect(outcomes?.subscriptionSpend).toBeCloseTo(556);
    expect(valueOf(outcomes?.delivery.deploymentsPerDay)?.toFixed(1)).toBe("3.2");
    expect(valueOf(outcomes?.delivery.changeFailureRate)?.toFixed(2)).toBe("0.04");
    expect(valueOf(outcomes?.delivery.leadTimeHours)).toBe(21);
    expect(valueOf(outcomes?.delivery.recoveryMinutes)).toBe(42);
    expect(outcomes?.cache?.readShare).toBeCloseTo(0.757, 3);
    expect(outcomes?.cache?.improvableSessions).toBe(43);
  });

  it("matches the approved AI spend by team design", () => {
    expect(company.spend).toBeCloseTo(21_616.12);
    expect(company.tokens).toBe(13_540_000_000);
    expect(company.sessions).toBe(930);
    expect(valueOf(company.costPerSession)).toBeCloseTo(22.32, 2);
    expect(valueOf(company.costPerMillionTokens)).toBeCloseTo(1.53, 2);
    expect(company.cache?.readShare).toBeCloseTo(0.756, 3);
    expect(company.cache?.improvableSessions).toBe(103);
    expect(teams.map(({ name, spend, sessions }) => [name, spend.toFixed(2), sessions])).toEqual([
      ["Engineering", "18122.11", 404],
      ["Operations", "1525.83", 194],
      ["Product & design", "1513.40", 185],
      ["Customer success", "454.78", 147],
    ]);
    const developer = teams[0].people.rows.find(({ id }) => id === "developer");
    expect([developer?.spend.toFixed(2), developer?.sessions, valueOf(developer?.mergedPrs)]).toEqual([
      "2532.08",
      93,
      32,
    ]);
  });

  it("matches the approved daily work for Developer", () => {
    const days = createDemoSource(NO_FACETS, null).activity({ teamId: "engineering", personId: "developer" }) ?? [];
    const total = (key: "byTask" | "byModel", name: string) => sum(days.map((day) => day[key][name]?.sessions ?? 0));
    expect(["code_review", "testing", "debugging", "feature"].map((task) => total("byTask", task))).toEqual([
      27, 24, 22, 20,
    ]);
    expect(["gpt-6.2-astra", "gpt-6.2-sol"].map((model) => total("byModel", model))).toEqual([48, 45]);
  });
});

const COMBINATIONS: readonly (readonly [Partial<FacetFilters>, Period | null])[] = [
  [{}, null],
  [{}, { start: "2026-10-20", end: "2026-12-05" }],
  [{ client: ["claude-code"], team: ["engineering"] }, null],
  [
    { client: ["codex", "cursor"], model: ["gpt-6.2-sol"] },
    { start: "2026-11-03", end: "2026-11-21" },
  ],
  [{ organization: ["operations-support"], project: ["reporting"] }, null],
  [
    { user: ["developer", "designer"], project: ["web-app"] },
    { start: "2026-12-07", end: "2026-12-13" },
  ],
  [{ model: ["claude-opus-5-6"] }, { start: "2026-07-01", end: "2026-12-16" }],
];

describe.each(COMBINATIONS)("filters %j over %j", (values, period) => {
  const source = createDemoSource(facets(values), period);
  const { company, teams, outcomes } = source.report;

  it("agrees across totals, teams, people, tasks, and daily work", () => {
    expect(company.sessions).toBeGreaterThan(0);
    expect(sum(teams.map(({ spend }) => spend))).toBeCloseTo(company.spend);
    expect(sum(teams.map(({ sessions }) => sessions ?? 0))).toBe(company.sessions);
    for (const team of teams) {
      expect(sum(team.people.rows.map(({ spend }) => spend))).toBeCloseTo(team.spend);
      for (const row of [team, ...team.people.rows]) {
        expect(sum(row.tasks.map(({ spend }) => spend))).toBeCloseTo(row.gatewaySpend ?? 0);
        const days = source.activity({ teamId: team.id, personId: row === team ? null : row.id }) ?? [];
        for (const key of ["byTask", "byModel"] as const) {
          const counts = days.flatMap((day) => Object.values(day[key]));
          expect(sum(counts.map(({ sessions }) => sessions))).toBe(row.sessions);
          expect(sum(counts.map(({ spend }) => spend))).toBeCloseTo(row.gatewaySpend ?? 0);
        }
      }
    }
  });

  it("ends the monthly chart on the same tokens and PRs as the headline", () => {
    if (!outcomes) return;
    const covered = outcomes.sameDaysEachMonth ? outcomes.months.slice(-1) : outcomes.months;
    expect(sum(covered.map(({ usage }) => usage))).toBe(valueOf(outcomes.tokens));
    if (outcomes.mergedPrs.kind === "value")
      expect(sum(covered.map(({ mergedPrs }) => mergedPrs ?? 0))).toBe(outcomes.mergedPrs.value);
  });
});

it.each(FACETS.map((facet) => [facet]))("splits every session across the %s options exactly once", (facet: Facet) => {
  const parts = DEMO_FACET_OPTIONS[facet].map(({ value }) => report({ [facet]: [value] }));
  expect(sum(parts.map(({ company }) => company.sessions))).toBe(930);
  expect(sum(parts.flatMap(({ teams }) => teams.map(({ gatewaySpend }) => gatewaySpend ?? 0)))).toBeCloseTo(20_760.12);
});

describe("measures that cannot be split", () => {
  it("marks PR and delivery measures unavailable by model instead of guessing", () => {
    const { outcomes, teams } = report({ model: ["gpt-6.2-sol"], client: ["codex"] });
    const measures = [outcomes?.mergedPrs, outcomes?.cycleHours, outcomes?.defects, outcomes?.costPerPr];
    const delivery = Object.values(outcomes?.delivery ?? {});
    for (const measure of [...measures, ...delivery, teams[0].mergedPrs])
      expect(measure).toEqual({ kind: "unavailable", reason: "notByModel" });
    expect(outcomes?.months.every(({ mergedPrs }) => mergedPrs === null)).toBe(true);
    expect(outcomes?.subscriptionSpend).toBeNull();
  });

  it("keeps merged PRs, cycle time, and cost per PR by client, but not defects or delivery health", () => {
    const { outcomes, teams } = report({ client: ["claude-code", "codex"] });
    const prs = valueOf(outcomes?.mergedPrs) ?? 0;
    expect(prs).toBeGreaterThan(0);
    expect(valueOf(outcomes?.cycleHours)).toBeGreaterThan(0);
    expect(valueOf(outcomes?.costPerPr)).toBeCloseTo((valueOf(outcomes?.spend) ?? 0) / prs);
    expect(outcomes?.months.at(-1)?.mergedPrs).toBe(prs);
    expect(valueOf(teams[0].mergedPrs)).toBe(prs);
    for (const measure of [outcomes?.defects, ...Object.values(outcomes?.delivery ?? {})])
      expect(measure).toEqual({ kind: "unavailable", reason: "notByClient" });
  });

  it("keeps a person's PRs but not service defects or deployments", () => {
    const { outcomes } = report({ user: ["developer"] });
    expect(valueOf(outcomes?.mergedPrs)).toBe(32);
    expect(outcomes?.defects).toEqual({ kind: "unavailable", reason: "notByPerson" });
  });

  it("has no outcomes for teams without linked delivery data", () => {
    expect(report({ team: ["operations"] }).outcomes).toBeNull();
  });
});

describe("previous period", () => {
  it("compares with the days before the range once it spans months", () => {
    const { previousPeriod } = report({}, { start: "2026-11-20", end: "2026-12-09" });
    expect(previousPeriod).toEqual({ start: "2026-10-31", end: "2026-11-19" });
  });

  it("drops the comparison when the earlier period is not covered", () => {
    const { previousPeriod, outcomes } = report({}, { start: "2026-07-01", end: "2026-07-16" });
    expect(previousPeriod).toBeNull();
    expect(outcomes?.spend).toMatchObject({ previous: null });
  });

  it("only counts days the data covers", () => {
    expect(report({}, { start: "2026-12-10", end: "2027-01-31" }).period).toEqual({
      start: "2026-12-10",
      end: "2026-12-16",
    });
  });
});

it("finds nothing for GitHub Copilot, which never reaches the gateway", () => {
  expect(report({ client: ["copilot"] }).company.sessions).toBe(0);
});

it("credits every merged PR to exactly one client, with unlinked PRs under other clients", () => {
  const byClient = DEMO_FACET_OPTIONS.client.map(({ value }) => report({ client: [value] }).outcomes);
  expect(sum(byClient.map((outcomes) => valueOf(outcomes?.mergedPrs) ?? 0))).toBe(238);
  const other = report({ client: ["other"] }).outcomes;
  expect(other?.unlinkedPrs).toBeGreaterThan(0);
  expect(other?.unlinkedPrs).toBeLessThanOrEqual(valueOf(other?.mergedPrs) ?? 0);
  expect(report({ client: ["claude-code"] }).outcomes?.unlinkedPrs).toBe(0);
  expect(report({ client: ["other"], model: ["gpt-6.2-sol"] }).outcomes?.unlinkedPrs).toBe(0);
});

it("lists every person behind a team's merged PRs when a client is picked", () => {
  DEMO_FACET_OPTIONS.client.forEach(({ value }) => {
    report({ client: [value] }).teams.forEach(({ mergedPrs, people }) => {
      const listed = sum(people.rows.map((person) => valueOf(person.mergedPrs) ?? 0));
      expect(listed, value).toBe(valueOf(mergedPrs) ?? 0);
    });
  });
});

it("lists only teams with spend, even when a team without spend has merged PRs", () => {
  expect(report({ project: ["public-api"], client: ["other"] }).teams).toEqual([]);
  const teams = report({ project: ["web-app"], client: ["other"] }).teams;
  expect(teams.map(({ id }) => id)).toEqual(["product-design"]);
});

describe("cache share", () => {
  it("is recomputed for the selected clients in both cards", () => {
    const shares = ["claude-code", "cursor", "gemini-cli"].map((client) => {
      const { outcomes, company } = report({ team: ["engineering"], client: [client] });
      expect(outcomes?.cache).toEqual(company.cache);
      return company.cache?.readShare ?? 0;
    });
    expect(new Set(shares.map((share) => share.toFixed(3))).size).toBe(3);
  });

  it("differs between the cards once other teams are in view", () => {
    const { outcomes, company } = report({ client: ["claude-code", "codex"] });
    expect(outcomes?.cache?.readShare).not.toBe(company.cache?.readShare);
  });
});
