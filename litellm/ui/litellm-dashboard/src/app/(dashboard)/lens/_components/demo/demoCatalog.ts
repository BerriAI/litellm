import type { Period } from "../insightsTypes";

export const DEMO_COVERAGE: Period = { start: "2026-07-01", end: "2026-12-16" };
export const DEMO_ENGINEERING = "engineering";

export const DEMO_ORGANIZATIONS = [
  { value: "product-engineering", label: "Product and engineering" },
  { value: "operations-support", label: "Operations and support" },
];

export const DEMO_TEAMS = [
  { value: DEMO_ENGINEERING, label: "Engineering", organization: "product-engineering" },
  { value: "operations", label: "Operations", organization: "operations-support" },
  { value: "product-design", label: "Product & design", organization: "product-engineering" },
  { value: "customer-success", label: "Customer success", organization: "operations-support" },
];

export const DEMO_PROJECTS = [
  { value: "web-app", label: "Web app" },
  { value: "mobile-app", label: "Mobile app" },
  { value: "public-api", label: "Public API" },
  { value: "infrastructure", label: "Infrastructure" },
  { value: "reporting", label: "Reporting" },
  { value: "design-system", label: "Design system" },
  { value: "help-center", label: "Help center" },
];

export const ASTRA = "gpt-6.2-astra";
export const SOL = "gpt-6.2-sol";
const OPUS = "claude-opus-5-6";
const SONNET = "claude-sonnet-5-5";
const FLASH = "gemini-3.8-flash";

export const DEMO_MODELS = [
  { value: ASTRA, costPerToken: 1.5 },
  { value: SOL, costPerToken: 0.9 },
  { value: OPUS, costPerToken: 1.7 },
  { value: SONNET, costPerToken: 1 },
  { value: FLASH, costPerToken: 0.5 },
];

export const MODELS_BY_CLIENT: Readonly<Record<string, readonly string[]>> = {
  "claude-code": [OPUS, SONNET, SONNET],
  "claude-desktop": [SONNET, OPUS],
  codex: [ASTRA, SOL],
  cursor: [SONNET, ASTRA, SOL, FLASH],
  opencode: [SOL, SONNET],
  antigravity: [FLASH],
  "gemini-cli": [FLASH],
  other: [SOL, SONNET, FLASH],
};

export const CACHE_LIFT_BY_CLIENT: Readonly<Record<string, number>> = {
  "claude-code": 0.06,
  "claude-desktop": 0.02,
  codex: 0.03,
  cursor: -0.05,
  opencode: -0.02,
  antigravity: -0.08,
  "gemini-cli": -0.1,
  other: -0.12,
};

export interface DemoPerson {
  id: string;
  name: string;
  team: string;
  sessions: number;
  mergedPrs: number;
  subscriptionCents: number;
  taskCents: Readonly<Record<string, number>>;
  projects: readonly string[];
  clients: readonly string[];
}

const ENGINEER = { team: DEMO_ENGINEERING, subscriptionCents: 13_900 };
const OPERATOR = { team: "operations", mergedPrs: 0, projects: ["infrastructure", "infrastructure", "reporting"] };
const DESIGNER = { team: "product-design", mergedPrs: 0, projects: ["design-system", "web-app", "mobile-app"] };
const SUPPORTER = { team: "customer-success", mergedPrs: 0, projects: ["help-center", "help-center", "reporting"] };

export const DEVELOPER = "developer";

export const DEMO_PEOPLE: readonly DemoPerson[] = [
  {
    ...ENGINEER,
    id: "developer-4",
    name: "Developer 4",
    sessions: 121,
    mergedPrs: 112,
    taskCents: { code_review: 338_251, debugging: 266_232, feature: 209_300, testing: 118_486 },
    projects: ["public-api", "web-app", "infrastructure"],
    clients: ["claude-code", "claude-code", "codex", "opencode"],
  },
  {
    ...ENGINEER,
    id: "developer-2",
    name: "Developer 2",
    sessions: 110,
    mergedPrs: 63,
    taskCents: { code_review: 164_582, debugging: 114_359, feature: 111_802, testing: 52_099 },
    projects: ["mobile-app", "public-api"],
    clients: ["cursor", "claude-code", "antigravity", "gemini-cli"],
  },
  {
    ...ENGINEER,
    id: DEVELOPER,
    name: "Developer",
    sessions: 93,
    mergedPrs: 32,
    taskCents: { code_review: 75_502, debugging: 61_302, feature: 57_002, testing: 45_502 },
    projects: ["web-app", "web-app", "public-api"],
    clients: ["claude-code", "codex", "codex", "cursor"],
  },
  {
    ...ENGINEER,
    id: "developer-3",
    name: "Developer 3",
    sessions: 80,
    mergedPrs: 31,
    taskCents: { code_review: 40_740, debugging: 50_482, feature: 31_371, testing: 19_599 },
    projects: ["mobile-app", "infrastructure"],
    clients: ["codex", "opencode", "gemini-cli", "other"],
  },
  {
    ...OPERATOR,
    id: "operations-lead",
    name: "Operations lead",
    sessions: 82,
    subscriptionCents: 4000,
    taskCents: { infra: 27_021, incident: 19_000, data: 14_000 },
    clients: ["claude-code", "claude-desktop", "other"],
  },
  {
    ...OPERATOR,
    id: "operations-analyst",
    name: "Operations analyst",
    sessions: 64,
    subscriptionCents: 3000,
    taskCents: { data: 25_290, docs: 14_000, infra: 9000 },
    clients: ["claude-desktop", "other"],
  },
  {
    ...OPERATOR,
    id: "operations-analyst-2",
    name: "Operations analyst 2",
    sessions: 48,
    subscriptionCents: 3000,
    taskCents: { infra: 15_272, docs: 10_000, incident: 9000 },
    clients: ["codex", "claude-desktop"],
  },
  {
    ...DESIGNER,
    id: "product-manager",
    name: "Product manager",
    sessions: 84,
    subscriptionCents: 4000,
    taskCents: { research: 35_215, docs: 21_000, data: 10_000 },
    clients: ["claude-desktop", "claude-desktop", "other"],
  },
  {
    ...DESIGNER,
    id: "designer",
    name: "Designer",
    sessions: 61,
    subscriptionCents: 3000,
    taskCents: { research: 21_835, docs: 15_000, data: 10_000 },
    clients: ["claude-desktop", "cursor"],
  },
  {
    ...DESIGNER,
    id: "product-manager-2",
    name: "Product manager 2",
    sessions: 40,
    subscriptionCents: 3000,
    taskCents: { docs: 14_290, research: 14_000 },
    clients: ["claude-desktop", "gemini-cli"],
  },
  {
    ...SUPPORTER,
    id: "support-lead",
    name: "Support lead",
    sessions: 88,
    subscriptionCents: 5000,
    taskCents: { research: 12_854, docs: 9000 },
    clients: ["other", "claude-desktop"],
  },
  {
    ...SUPPORTER,
    id: "support-specialist",
    name: "Support specialist",
    sessions: 59,
    subscriptionCents: 5000,
    taskCents: { research: 8624, docs: 5000 },
    clients: ["other"],
  },
];

export const DEVELOPER_DAILY_SESSIONS: Readonly<Record<string, readonly number[]>> = {
  code_review: [2, 4, 3, 1, 0, 3, 1, 3, 3, 1, 0, 0, 1, 4, 1, 0],
  testing: [2, 1, 2, 0, 0, 2, 3, 0, 2, 1, 0, 0, 3, 3, 2, 3],
  debugging: [2, 1, 2, 0, 0, 1, 1, 4, 1, 3, 0, 0, 3, 1, 1, 2],
  feature: [2, 1, 0, 0, 0, 1, 3, 2, 1, 1, 0, 0, 3, 2, 3, 1],
};
export const DEVELOPER_DAILY_ASTRA = [2, 3, 1, 0, 0, 4, 2, 7, 5, 4, 0, 0, 5, 7, 5, 3];
export const DECEMBER_DAY_SHAPE = [8, 7, 7, 1, 0, 7, 8, 9, 7, 6, 0, 0, 10, 10, 7, 6];

export interface UsageTotals {
  cents: number;
  tokens: number;
  cachedShare: number;
  improvable: number;
}

export interface DemoBlock extends Period {
  engineering: UsageTotals;
  others: UsageTotals;
  mergedPrs: number;
  cycleHours: number;
  defects: number;
  deployments: number;
  failures: number;
  leadHours: number;
  recoveryMinutes: number;
}

type BlockRow = readonly [
  start: string,
  end: string,
  engineeringCents: number,
  engineeringTokens: number,
  mergedPrs: number,
  cycleHours: number,
  defects: number,
  deployments: number,
  failures: number,
  leadHours: number,
  recoveryMinutes: number,
];

const DECEMBER_CENTS = 1_756_611;
const OTHER_DECEMBER = { cents: 319_401, tokens: 3_660_000_000, cachedShare: 0.7533, improvable: 60 };

const BLOCK_ROWS: readonly BlockRow[] = [
  ["2026-07-01", "2026-07-16", 998_400, 5_200_000_000, 168, 28, 11, 36, 4, 33, 70],
  ["2026-07-17", "2026-07-31", 1_050_000, 5_400_000_000, 158, 27, 10, 35, 4, 32, 68],
  ["2026-08-01", "2026-08-16", 1_197_000, 6_300_000_000, 180, 26, 10, 38, 4, 31, 64],
  ["2026-08-17", "2026-08-31", 1_140_000, 6_000_000_000, 166, 26, 9, 37, 3, 30, 62],
  ["2026-09-01", "2026-09-16", 1_130_000, 6_000_000_000, 177, 25, 9, 40, 3, 29, 60],
  ["2026-09-17", "2026-09-30", 1_190_000, 6_400_000_000, 170, 24, 9, 39, 3, 28, 57],
  ["2026-10-01", "2026-10-16", 1_340_000, 7_200_000_000, 202, 23, 9, 43, 3, 27, 55],
  ["2026-10-17", "2026-10-31", 1_390_000, 7_500_000_000, 190, 22, 8, 42, 3, 26, 53],
  ["2026-11-01", "2026-11-16", 1_544_312, 8_200_000_000, 216, 21, 8, 46, 3, 25, 50],
  ["2026-11-17", "2026-11-30", 1_480_000, 8_100_000_000, 196, 19, 7, 43, 2, 23, 47],
  ["2026-12-01", "2026-12-16", DECEMBER_CENTS, 9_880_000_000, 238, 17, 6, 51, 2, 21, 42],
];

export const DEMO_BLOCKS: readonly DemoBlock[] = BLOCK_ROWS.map(
  ([start, end, cents, tokens, mergedPrs, cycleHours, defects, deployments, failures, leadHours, recoveryMinutes]) => {
    const scale = tokens / 9_880_000_000;
    const latest = cents === DECEMBER_CENTS;
    return {
      start,
      end,
      engineering: {
        cents,
        tokens,
        cachedShare: latest ? 0.757 : 0.68 + 0.07 * scale,
        improvable: Math.round(43 * scale),
      },
      others: {
        cents: Math.round(OTHER_DECEMBER.cents * scale),
        tokens: Math.round(OTHER_DECEMBER.tokens * scale),
        cachedShare: latest ? OTHER_DECEMBER.cachedShare : 0.68 + 0.06 * scale,
        improvable: Math.round(OTHER_DECEMBER.improvable * scale),
      },
      mergedPrs,
      cycleHours,
      defects,
      deployments,
      failures,
      leadHours,
      recoveryMinutes,
    };
  },
);
