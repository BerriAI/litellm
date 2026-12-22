import { describe, expect, it } from "vitest";
import type { ActivityDay, SpendInsights } from "./spendInsightsApi";
import {
  activityBreakdown,
  foldTasks,
  headlineUsd,
  heatWeight,
  OTHER_SERIES,
  outcomesModel,
  periodLabel,
  signedPercent,
  exactUsd,
  insightsWindow,
  monthLabel,
  roi,
  spendKpis,
  spendUsd,
  taskShares,
} from "./spendInsightsData";

const insights = (overrides: Partial<SpendInsights> = {}): SpendInsights => ({
  total_spend: 1000,
  labeled_spend: 800,
  total_tokens: 4_000_000,
  sessions: 50,
  by_task: [
    { task: "debugging", spend: 200 },
    { task: "code_review", spend: 400 },
    { task: "docs", spend: 0 },
    { task: "feature", spend: 200 },
  ],
  by_team: [],
  by_month: [],
  ...overrides,
});

describe("taskShares", () => {
  it("ranks tasks with shares of total spend and puts the unlabeled remainder last", () => {
    expect(taskShares(insights())).toEqual([
      { task: "code_review", spend: 400, share: 40 },
      { task: "debugging", spend: 200, share: 20 },
      { task: "feature", spend: 200, share: 20 },
      { task: "unlabeled", spend: 200, share: 20 },
    ]);
  });

  it("adds up to total spend", () => {
    const rows = taskShares(insights({ total_spend: 21_616 }));
    expect(rows.reduce((sum, row) => sum + row.spend, 0)).toBeCloseTo(21_616);
    expect(rows.reduce((sum, row) => sum + row.share, 0)).toBeCloseTo(100);
  });

  it("has no unlabeled row when every dollar is labeled", () => {
    expect(taskShares(insights({ total_spend: 800 })).map((row) => row.task)).not.toContain("unlabeled");
  });

  it("shows all spend as unlabeled before anything is labeled, and nothing without spend", () => {
    expect(taskShares(insights({ by_task: [] }))).toEqual([{ task: "unlabeled", spend: 1000, share: 100 }]);
    expect(taskShares(insights({ total_spend: 0, by_task: [] }))).toEqual([]);
  });
});

describe("taskShares with subscriptions", () => {
  it("measures labels against gateway spend, so subscriptions are not called unlabeled", () => {
    const rows = taskShares(insights({ gateway_spend: 800 }));
    expect(rows.map((row) => row.task)).not.toContain("unlabeled");
    expect(rows[0]).toEqual({ task: "code_review", spend: 400, share: 50 });
  });
});

describe("foldTasks", () => {
  it("folds the smallest tasks into one row, keeps unlabeled last, and keeps the total", () => {
    const shares = taskShares(insights());
    const folded = foldTasks(shares, 2);
    expect(folded.map((row) => row.task)).toEqual(["code_review", "other_tasks", "unlabeled"]);
    expect(folded.reduce((sum, row) => sum + row.spend, 0)).toBe(1000);
  });

  it("changes nothing when every labeled task fits", () => {
    const shares = taskShares(insights());
    expect(foldTasks(shares, 3)).toEqual(shares);
  });
});

describe("spendKpis", () => {
  it("derives per-session and per-1M-token cost", () => {
    const expected = { spend: 1000, tokens: 4_000_000, costPerSession: 20, costPerMillionTokens: 250 };
    expect(spendKpis(insights())).toEqual(expected);
  });

  it("divides the headline spend by the displayed sessions and tokens", () => {
    const kpis = spendKpis(insights({ total_spend: 21_616, sessions: 931, total_tokens: 13_510_000_000 }));
    expect(kpis.costPerSession! * 931).toBeCloseTo(kpis.spend);
    expect((kpis.costPerMillionTokens! * 13_510_000_000) / 1_000_000).toBeCloseTo(kpis.spend);
  });

  it("leaves ratios empty instead of dividing by zero", () => {
    const kpis = spendKpis(insights({ sessions: 0, total_tokens: 0 }));
    expect(kpis.costPerSession).toBeNull();
    expect(kpis.costPerMillionTokens).toBeNull();
  });
});

describe("roi", () => {
  it("divides spend by merged PRs over months that track PRs only", () => {
    expect(
      roi([
        { month: "2026-10", spend: 500, merged_prs: null },
        { month: "2026-11", spend: 300, merged_prs: 10 },
        { month: "2026-12", spend: 100, merged_prs: 10 },
      ]),
    ).toEqual({ mergedPrs: 20, costPerMergedPr: 20 });
  });

  it("reports nothing when GitHub is not connected", () => {
    expect(roi([{ month: "2026-12", spend: 100, merged_prs: null }])).toEqual({
      mergedPrs: null,
      costPerMergedPr: null,
    });
  });

  it("does not divide by zero merged PRs", () => {
    expect(roi([{ month: "2026-12", spend: 100, merged_prs: 0 }])).toEqual({ mergedPrs: 0, costPerMergedPr: null });
  });
});

describe("insightsWindow", () => {
  it("covers the current month and the five before it", () => {
    expect(insightsWindow(new Date("2026-03-15T12:00:00Z"))).toEqual({
      start_date: "2025-10-01",
      end_date: "2026-03-15",
    });
  });
});

describe("monthLabel", () => {
  it("formats a month key and keeps an unparseable one as is", () => {
    expect(monthLabel("2026-01", "en-US")).toBe("Jan");
    expect(monthLabel("unknown", "en-US")).toBe("unknown");
  });
});

describe("exactUsd", () => {
  it("shows the headline to the cent so two requests visibly move a four-figure total", () => {
    expect(exactUsd(2451.764)).toBe("$2,451.76");
    expect(exactUsd(2452.904)).not.toBe(exactUsd(2451.764));
    expect(exactUsd(0.00004708)).toBe("$0.0000471");
  });
});

describe("spendUsd", () => {
  it("keeps sub-cent spend visible so two small requests change the total", () => {
    expect(spendUsd(0.00004708)).toBe("$0.0000471");
    expect(spendUsd(0.00009416)).not.toBe(spendUsd(0.00004708));
  });

  it("uses the compact format from a cent up and for zero", () => {
    expect(spendUsd(0)).toBe("$0");
    expect(spendUsd(57050)).toBe("$57.1K");
  });
});

describe("outcomesModel without measured outcomes", () => {
  const months = [
    { month: "2026-11", spend: 400, merged_prs: 4 },
    { month: "2026-12", spend: 600, merged_prs: 6 },
  ];

  it("charts spend and leaves unmeasured values empty instead of zero", () => {
    const model = outcomesModel(insights({ by_month: months }));
    expect(model).toMatchObject({ mergedPrs: 10, costPerPr: 100, usageUnit: "spend" });
    expect(model).toMatchObject({ cycleHours: null, defects: null, deltas: null, delivery: null, cache: null });
    expect(model.months.map((row) => row.usage)).toEqual([400, 600]);
  });

  it("charts tokens only once every month has them", () => {
    const withTokens = months.map((row, i) => ({ ...row, total_tokens: 1000 + i }));
    expect(outcomesModel(insights({ by_month: withTokens }))).toMatchObject({
      usageUnit: "tokens",
      months: [{ usage: 1000 }, { usage: 1001 }],
    });
    const partial = [months[0], withTokens[1]];
    expect(outcomesModel(insights({ by_month: partial })).usageUnit).toBe("spend");
  });
});

describe("activityBreakdown", () => {
  const count = (sessions: number) => ({ sessions, spend: sessions * 2 });
  const day = (date: string, tasks: Record<string, number>): ActivityDay => ({
    date,
    by_task: Object.fromEntries(Object.entries(tasks).map(([task, sessions]) => [task, count(sessions)])),
    by_model: {},
  });

  it("ranks series by sessions and fills days a task was not used", () => {
    const result = activityBreakdown(
      [day("2026-12-01", { testing: 1 }), day("2026-12-02", { code_review: 5 })],
      "by_task",
      "spend",
    );
    expect(result.series.map(({ key, total }) => [key, total])).toEqual([
      ["code_review", 10],
      ["testing", 2],
    ]);
    expect(result.days[0]).toEqual({ date: "2026-12-01", testing: 2, code_review: 0 });
    expect(result.total).toBe(12);
  });

  it("folds series past the palette into Other and never repeats a color", () => {
    const tasks = { code_review: 9, testing: 8, debugging: 7, feature: 6, docs: 5, infra: 4, data: 3, research: 2 };
    const { series, days, total } = activityBreakdown([day("2026-12-01", tasks)], "by_task", "sessions");
    expect(series.at(-1)).toMatchObject({ key: OTHER_SERIES, total: 5 });
    expect(days[0][OTHER_SERIES]).toBe(5);
    expect(new Set(series.map(({ color }) => color)).size).toBe(series.length);
    expect(series.reduce((sum, row) => sum + row.total, 0)).toBe(total);
  });

  it("gives code review the same color whatever else is on the chart", () => {
    const colorOf = (tasks: Record<string, number>) =>
      activityBreakdown([day("2026-12-01", tasks)], "by_task", "sessions").series.find(
        ({ key }) => key === "code_review",
      )?.color;
    expect(colorOf({ code_review: 1, docs: 9 })).toBe(colorOf({ code_review: 9, infra: 1, testing: 3 }));
  });
});

describe("heatWeight", () => {
  it("grows with the value, keeps small values visible, and leaves missing values blank", () => {
    expect(heatWeight(100, 100)).toBe(100);
    expect(heatWeight(50, 100)).toBeLessThan(heatWeight(60, 100));
    expect(heatWeight(0.01, 100)).toBeGreaterThan(0);
    expect(heatWeight(null, 100)).toBe(0);
    expect(heatWeight(0, 0)).toBe(0);
  });
});

describe("labels", () => {
  it("keeps cents until five figures", () => {
    expect(headlineUsd(1234.5)).toBe("$1,234.50");
    expect(headlineUsd(18_122.11)).toBe("$18,122");
  });

  it("signs changes in both directions", () => {
    expect(signedPercent(0.1327)).toBe("+13.3%");
    expect(signedPercent(-0.25)).toBe("-25.0%");
  });

  it("keeps the calendar day of a UTC period", () => {
    expect(periodLabel("2026-12-01", "2026-12-16", "en-US")).toMatch(/^Dec 1\s–\s16, 2026$/);
  });
});
