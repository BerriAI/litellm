import { describe, expect, it } from "vitest";
import type { SpendInsights } from "./spendInsightsApi";
import {
  cellIntensity,
  heatmapMax,
  insightsWindow,
  monthLabel,
  roi,
  spendKpis,
  spendSummary,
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
  it("ranks tasks by spend with shares of labeled spend, dropping empty tasks", () => {
    expect(taskShares(insights().by_task)).toEqual([
      { task: "code_review", spend: 400, share: 50 },
      { task: "debugging", spend: 200, share: 25 },
      { task: "feature", spend: 200, share: 25 },
    ]);
  });

  it("returns nothing when there is no labeled spend", () => {
    expect(taskShares([{ task: "feature", spend: 0 }])).toEqual([]);
  });
});

describe("spendKpis", () => {
  it("derives per-session and per-1M-token cost", () => {
    const expected = { spend: 1000, tokens: 4_000_000, costPerSession: 20, costPerMillionTokens: 250 };
    expect(spendKpis(insights())).toEqual(expected);
  });

  it("leaves ratios empty instead of dividing by zero", () => {
    const kpis = spendKpis(insights({ sessions: 0, total_tokens: 0 }));
    expect(kpis.costPerSession).toBeNull();
    expect(kpis.costPerMillionTokens).toBeNull();
  });
});

describe("spendSummary", () => {
  it("names the top two tasks, their combined share and the labeled spend", () => {
    const expected = { kind: "top_two", first: "code_review", second: "debugging", share: 75, labeledSpend: 800 };
    expect(spendSummary(insights())).toEqual(expected);
  });

  it("handles a single task", () => {
    expect(spendSummary(insights({ by_task: [{ task: "testing", spend: 5 }], labeled_spend: 5 }))).toEqual({
      kind: "single",
      task: "testing",
      labeledSpend: 5,
    });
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
