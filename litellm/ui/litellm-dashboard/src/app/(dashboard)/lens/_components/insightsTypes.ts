export const FACETS = ["organization", "team", "project", "user", "client", "model"] as const;
export type Facet = (typeof FACETS)[number];
export type FacetFilters = Readonly<Record<Facet, readonly string[]>>;

export interface Period {
  start: string;
  end: string;
}

export interface FacetOption {
  value: string;
  label: string;
}

export type FacetOptions = Readonly<Record<Facet, readonly FacetOption[]>>;

export type UnavailableReason = "notConnected" | "notByClient" | "notByModel" | "notByPerson" | "noData";

export type Measure =
  | { kind: "value"; value: number; previous: number | null }
  | { kind: "unavailable"; reason: UnavailableReason };

export interface TaskSpend {
  task: string;
  spend: number;
}

export interface CacheUse {
  readShare: number;
  improvableSessions: number;
}

export interface OutcomeMonth {
  month: string;
  usage: number;
  mergedPrs: number | null;
}

export interface DeliveryHealth {
  deploymentsPerDay: Measure;
  changeFailureRate: Measure;
  leadTimeHours: Measure;
  recoveryMinutes: Measure;
}

export interface OutcomesReport {
  scopeName: string | null;
  spend: Measure;
  tokens: Measure;
  costPerMillionTokens: Measure;
  mergedPrs: Measure;
  cycleHours: Measure;
  defects: Measure;
  costPerPr: Measure;
  usageUnit: "tokens" | "spend";
  months: readonly OutcomeMonth[];
  sameDaysEachMonth: boolean;
  tasks: readonly TaskSpend[];
  classifiedSpend: number;
  subscriptionSpend: number | null;
  delivery: DeliveryHealth;
  cache: CacheUse | null;
  isNarrowed: boolean;
  unlinkedPrs: number;
}

export interface CompanyReport {
  spend: number;
  gatewaySpend: number | null;
  tokens: number;
  sessions: number;
  costPerSession: Measure;
  costPerMillionTokens: Measure;
  cache: CacheUse | null;
}

export interface SpendRow {
  id: string;
  name: string;
  spend: number;
  gatewaySpend: number | null;
  subscriptionSpend: number | null;
  sessions: number | null;
  mergedPrs: Measure;
  tasks: readonly TaskSpend[];
}

export interface TeamRow extends SpendRow {
  people: { status: "loading" | "error" | "ready"; rows: readonly SpendRow[] };
}

export interface InsightsReport {
  period: Period;
  previousPeriod: Period | null;
  outcomes: OutcomesReport | null;
  company: CompanyReport;
  teams: readonly TeamRow[];
}

export interface ActivityCount {
  sessions: number;
  spend: number;
}

export interface ActivityDay {
  date: string;
  byTask: Readonly<Record<string, ActivityCount>>;
  byModel: Readonly<Record<string, ActivityCount>>;
}

export interface RowSelection {
  teamId: string;
  personId: string | null;
}

export interface InsightsSource {
  isDemo: boolean;
  today: string;
  facetOptions: FacetOptions | null;
  defaultSelection: RowSelection | null;
  report: InsightsReport;
  activity: (selection: RowSelection) => readonly ActivityDay[] | null;
}
