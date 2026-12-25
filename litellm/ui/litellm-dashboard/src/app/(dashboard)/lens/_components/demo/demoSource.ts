import type {
  ActivityCount,
  ActivityDay,
  CacheUse,
  DeliveryHealth,
  FacetFilters,
  FacetOptions,
  InsightsReport,
  InsightsSource,
  Measure,
  OutcomesReport,
  Period,
  RowSelection,
  SpendRow,
  TaskSpend,
  UnavailableReason,
} from "../insightsTypes";
import { CLIENTS, OTHER_CLIENT } from "../clientCatalog";
import { groupBy } from "../groupBy";
import {
  chartPeriods,
  dayCount,
  daysIn,
  isSingleMonth,
  isWithin,
  monthToDate,
  overlap,
  previousPeriod,
} from "../periods";
import {
  DEMO_COVERAGE,
  DEMO_ENGINEERING,
  DEMO_MODELS,
  DEMO_ORGANIZATIONS,
  DEMO_PEOPLE,
  DEMO_PROJECTS,
  DEMO_TEAMS,
  type DemoPerson,
  DEVELOPER,
} from "./demoCatalog";
import { type DemoRecords, demoRecords, type DemoSession } from "./demoRecords";

const SUBSCRIPTION_PERIOD_DAYS = dayCount(monthToDate(DEMO_COVERAGE.end));

export const DEMO_FACET_OPTIONS: FacetOptions = {
  organization: DEMO_ORGANIZATIONS,
  team: DEMO_TEAMS.map(({ value, label }) => ({ value, label })),
  project: DEMO_PROJECTS,
  user: DEMO_PEOPLE.map(({ id, name }) => ({ value: id, label: name })),
  client: CLIENTS.map(({ id, label }) => ({ value: id, label })),
  model: DEMO_MODELS.map(({ value }) => ({ value, label: value })),
};

const sum = (values: readonly number[]): number => values.reduce((total, value) => total + value, 0);
const dollars = (cents: number): number => cents / 100;

const median = (values: readonly number[]): number | null => {
  if (values.length === 0) return null;
  const sorted = values.toSorted((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};

const allows = (selected: readonly string[], value: string): boolean =>
  selected.length === 0 || selected.includes(value);

const unavailable = (reason: UnavailableReason): Measure => ({ kind: "unavailable", reason });

const measure = (value: number | null, previous: number | null): Measure =>
  value === null ? unavailable("noData") : { kind: "value", value, previous };

const ratio = (value: number, by: number): number | null => (by > 0 ? value / by : null);

const teamOrganization = new Map(DEMO_TEAMS.map(({ value, organization }) => [value, organization]));

interface Slice extends DemoRecords {
  people: readonly DemoPerson[];
  subscriptionCents: number | null;
  days: number;
}

const sliceRecords = (filters: FacetFilters, people: readonly DemoPerson[], period: Period | null): Slice => {
  const records = demoRecords();
  const ids = new Set(people.map(({ id }) => id));
  const inPeriod = ({ day }: { day: string }) => period !== null && isWithin(day, period);
  const inScope = (record: { day: string; user: string }) => inPeriod(record) && ids.has(record.user);
  const inProject = ({ project }: { project: string }) => allows(filters.project, project);
  const splitsGateway = filters.project.length + filters.client.length + filters.model.length > 0;
  const days = period ? dayCount(period) : 0;
  const byClientAndModel = ({ client, model }: { client: string; model: string }) =>
    allows(filters.client, client) && allows(filters.model, model);
  const engineering = people.some(({ team }) => team === DEMO_ENGINEERING);
  return {
    people,
    days,
    sessions: records.sessions.filter((session) => inScope(session) && inProject(session) && byClientAndModel(session)),
    pullRequests: records.pullRequests.filter(
      (pr) => inScope(pr) && inProject(pr) && allows(filters.client, pr.client ?? OTHER_CLIENT),
    ),
    defects: records.defects.filter((defect) => engineering && inPeriod(defect) && inProject(defect)),
    deployments: records.deployments.filter((deploy) => engineering && inPeriod(deploy) && inProject(deploy)),
    subscriptionCents: splitsGateway
      ? null
      : sum(people.map(({ subscriptionCents }) => (subscriptionCents / SUBSCRIPTION_PERIOD_DAYS) * days)),
  };
};

const gatewayCents = (slice: Slice): number => sum(slice.sessions.map(({ cents }) => cents));
const totalCents = (slice: Slice): number => gatewayCents(slice) + (slice.subscriptionCents ?? 0);
const tokensIn = (slice: Slice): number => sum(slice.sessions.map(({ tokens }) => tokens));

const taskSpend = (sessions: readonly DemoSession[]): TaskSpend[] =>
  [...groupBy(sessions, ({ task }) => task)]
    .map(([task, rows]) => ({ task, spend: dollars(sum(rows.map(({ cents }) => cents))) }))
    .sort((a, b) => b.spend - a.spend);

const cacheUse = ({ sessions }: Slice): CacheUse | null => {
  const input = sum(sessions.map(({ inputTokens }) => inputTokens));
  if (input === 0) return null;
  return {
    readShare: sum(sessions.map(({ cachedTokens }) => cachedTokens)) / input,
    improvableSessions: sessions.filter(({ improvable }) => improvable).length,
  };
};

const mergedPrs = (filters: FacetFilters, now: Slice, before: Slice | null): Measure =>
  filters.model.length > 0
    ? unavailable("notByModel")
    : measure(now.pullRequests.length, before && before.pullRequests.length);

const serviceMeasure = (filters: FacetFilters, value: () => Measure): Measure => {
  if (filters.model.length > 0) return unavailable("notByModel");
  if (filters.client.length > 0) return unavailable("notByClient");
  return filters.user.length > 0 ? unavailable("notByPerson") : value();
};

const deliveryHealth = (filters: FacetFilters, now: Slice): DeliveryHealth => {
  const { deployments } = now;
  const recoveries = deployments.flatMap(({ recoveryMinutes }) => recoveryMinutes ?? []);
  const service = (value: number | null) => serviceMeasure(filters, () => measure(value, null));
  return {
    deploymentsPerDay: service(ratio(deployments.length, now.days)),
    changeFailureRate: service(ratio(recoveries.length, deployments.length)),
    leadTimeHours: service(median(deployments.map(({ leadHours }) => leadHours))),
    recoveryMinutes: service(median(recoveries)),
  };
};

const costPerMillion = (slice: Slice): number | null =>
  ratio(dollars(gatewayCents(slice)) * 1_000_000, tokensIn(slice));

const outcomesScope = (filters: FacetFilters, people: readonly DemoPerson[]): string | null => {
  if (filters.user.length === 0) return DEMO_TEAMS.find(({ value }) => value === DEMO_ENGINEERING)?.label ?? null;
  return people.length === 1 ? people[0].name : null;
};

interface Windows {
  period: Period;
  data: Period | null;
  previous: Period | null;
}

const outcomesReport = (
  filters: FacetFilters,
  people: readonly DemoPerson[],
  { period, data, previous }: Windows,
): OutcomesReport | null => {
  const engineers = people.filter(({ team }) => team === DEMO_ENGINEERING);
  const now = sliceRecords(filters, engineers, data);
  if (engineers.length === 0 || (now.sessions.length === 0 && now.pullRequests.length === 0)) return null;
  const before = previous && sliceRecords(filters, engineers, previous);
  const prs = mergedPrs(filters, now, before);
  const splitByModel = prs.kind === "unavailable";
  const countsUnlinked = !splitByModel && filters.client.includes(OTHER_CLIENT);
  const months = chartPeriods(period).flatMap(({ month, period: window }) => {
    const covered = overlap(window, DEMO_COVERAGE);
    if (!covered) return [];
    const slice = sliceRecords(filters, engineers, covered);
    return [{ month, usage: tokensIn(slice), mergedPrs: splitByModel ? null : slice.pullRequests.length }];
  });
  const cycle = (slice: Slice) => median(slice.pullRequests.map(({ cycleHours }) => cycleHours));
  const perPr = (slice: Slice) => ratio(dollars(totalCents(slice)), slice.pullRequests.length);
  return {
    scopeName: outcomesScope(filters, engineers),
    spend: measure(dollars(totalCents(now)), before && dollars(totalCents(before))),
    tokens: measure(tokensIn(now), before && tokensIn(before)),
    costPerMillionTokens: measure(costPerMillion(now), before && costPerMillion(before)),
    mergedPrs: prs,
    cycleHours: splitByModel ? prs : measure(cycle(now), before && cycle(before)),
    defects: serviceMeasure(filters, () => measure(now.defects.length, before && before.defects.length)),
    costPerPr: splitByModel ? prs : measure(perPr(now), before && perPr(before)),
    usageUnit: "tokens",
    months,
    sameDaysEachMonth: isSingleMonth(period),
    tasks: taskSpend(now.sessions),
    classifiedSpend: dollars(gatewayCents(now)),
    subscriptionSpend: now.subscriptionCents === null ? null : dollars(now.subscriptionCents),
    delivery: deliveryHealth(filters, now),
    cache: cacheUse(now),
    isNarrowed: filters.project.length + filters.client.length > 0,
    unlinkedPrs: countsUnlinked ? now.pullRequests.filter(({ client }) => client === null).length : 0,
  };
};

const spendRow = (filters: FacetFilters, id: string, name: string, slice: Slice): SpendRow => ({
  id,
  name,
  spend: dollars(totalCents(slice)),
  gatewaySpend: dollars(gatewayCents(slice)),
  subscriptionSpend: slice.subscriptionCents === null ? null : dollars(slice.subscriptionCents),
  sessions: slice.sessions.length,
  mergedPrs: slice.people.some(({ team }) => team === DEMO_ENGINEERING)
    ? mergedPrs(filters, slice, null)
    : unavailable("noData"),
  tasks: taskSpend(slice.sessions),
});

const isActive = ({ spend, mergedPrs: prs }: SpendRow): boolean => spend > 0 || (prs.kind === "value" && prs.value > 0);
const bySpend = (a: SpendRow, b: SpendRow): number => b.spend - a.spend;

const count = (sessions: readonly DemoSession[]): ActivityCount => ({
  sessions: sessions.length,
  spend: dollars(sum(sessions.map(({ cents }) => cents))),
});

const countBy = (sessions: readonly DemoSession[], key: "task" | "model"): Record<string, ActivityCount> =>
  Object.fromEntries([...groupBy(sessions, (session) => session[key])].map(([name, rows]) => [name, count(rows)]));

export const createDemoSource = (filters: FacetFilters, requested: Period | null): InsightsSource => {
  const period = requested ?? monthToDate(DEMO_COVERAGE.end);
  const data = overlap(period, DEMO_COVERAGE);
  const shown = data ?? period;
  const before = previousPeriod(shown);
  const previous = data && before.start >= DEMO_COVERAGE.start ? before : null;
  const people = DEMO_PEOPLE.filter(
    ({ id, team }) =>
      allows(filters.user, id) &&
      allows(filters.team, team) &&
      allows(filters.organization, teamOrganization.get(team) ?? ""),
  );
  const company = sliceRecords(filters, people, data);
  const teams = DEMO_TEAMS.map(({ value, label }) => {
    const members = people.filter(({ team }) => team === value);
    return {
      ...spendRow(filters, value, label, sliceRecords(filters, members, data)),
      people: {
        status: "ready" as const,
        rows: members
          .map((person) => spendRow(filters, person.id, person.name, sliceRecords(filters, [person], data)))
          .filter(isActive)
          .sort(bySpend),
      },
    };
  });
  const report: InsightsReport = {
    period: shown,
    previousPeriod: previous,
    outcomes: outcomesReport(filters, people, { period: shown, data, previous }),
    company: {
      spend: dollars(totalCents(company)),
      gatewaySpend: company.subscriptionCents === null ? null : dollars(gatewayCents(company)),
      tokens: tokensIn(company),
      sessions: company.sessions.length,
      costPerSession: measure(ratio(dollars(gatewayCents(company)), company.sessions.length), null),
      costPerMillionTokens: measure(costPerMillion(company), null),
      cache: cacheUse(company),
    },
    teams: teams.filter(({ spend }) => spend > 0).sort(bySpend),
  };
  const activity = ({ teamId, personId }: RowSelection): ActivityDay[] => {
    const byDay = groupBy(
      company.sessions.filter(({ team, user }) => team === teamId && (personId === null || user === personId)),
      ({ day }) => day,
    );
    return daysIn(shown).map((date) => ({
      date,
      byTask: countBy(byDay.get(date) ?? [], "task"),
      byModel: countBy(byDay.get(date) ?? [], "model"),
    }));
  };
  return {
    isDemo: true,
    today: DEMO_COVERAGE.end,
    facetOptions: DEMO_FACET_OPTIONS,
    defaultSelection: { teamId: DEMO_ENGINEERING, personId: DEVELOPER },
    report,
    activity,
  };
};
