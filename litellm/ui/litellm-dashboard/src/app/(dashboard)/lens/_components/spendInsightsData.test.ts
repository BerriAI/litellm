import { describe, expect, it } from "vitest";
import type { SpendInsights } from "./spendInsightsApi";
import {
  cellIntensity,
  exactUsd,
  heatmapMax,
  insightsWindow,
  monthLabel,
  roi,
  spendKpis,
  spendSummary,
  spendUsd,
  taskShares,
  withUnlabeled,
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

describe("withUnlabeled", () => {
  it("adds the remainder of a row's spend as an unlabeled cell", () => {
    expect(withUnlabeled({ feature: 30, docs: 10 }, 100)).toEqual({ feature: 30, docs: 10, unlabeled: 60 });
  });

  it("leaves a fully labeled row unchanged", () => {
    expect(withUnlabeled({ feature: 100 }, 100)).toEqual({ feature: 100 });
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

describe("spendSummary", () => {
  it("names the top two labeled tasks and their combined share of total spend", () => {
    const expected = { kind: "top_two", first: "code_review", second: "debugging", share: 60, totalSpend: 1000 };
    expect(spendSummary(insights())).toEqual(expected);
  });

  it("handles a single labeled task", () => {
    const summary = spendSummary(insights({ by_task: [{ task: "testing", spend: 250 }] }));
    const expected = { kind: "single", task: "testing", share: 25, totalSpend: 1000 };
    expect(summary).toEqual(expected);
  });

  it("is empty without labeled spend", () => {
    expect(spendSummary(insights({ by_task: [] }))).toBeNull();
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

describe("heatmap scale", () => {
  it("scales cells against the largest cell", () => {
    const max = heatmapMax([{ by_task: { feature: 50, docs: 10 } }, { by_task: { feature: 100 } }]);
    expect(max).toBe(100);
    expect(cellIntensity(50, max)).toBe(0.5);
    expect(cellIntensity(100, max)).toBe(1);
  });

  it("keeps tiny spend visible and empty cells blank", () => {
    expect(cellIntensity(0.01, 100)).toBeGreaterThan(0);
    expect(cellIntensity(undefined, 100)).toBe(0);
    expect(cellIntensity(0, 100)).toBe(0);
    expect(heatmapMax([])).toBe(0);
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
    expect(monthLabel("2026-01", "en-US")).toBe("Jan 26");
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
