import { expect, it } from "vitest";
import i18n from "@/i18n/i18n";
import { companySubject, teamSubject } from "./spendInsightsData";
import { DEMO_INSIGHTS } from "./spendInsightsDemo";
import { insightsReport } from "./spendInsightsExport";

const subjects = [companySubject(DEMO_INSIGHTS, "all", "All teams"), ...DEMO_INSIGHTS.by_team.map(teamSubject)];
const report = insightsReport(DEMO_INSIGHTS, subjects, i18n.t);
const value = (scope: string, metric: string) => report.find((row) => row.Scope === scope && row.Metric === metric);

it("labels every number with its scope and compares periods only where both were measured", () => {
  expect(value("All teams", "AI spend")).toMatchObject({ "Current period": 21616.12, "Previous period": "" });
  expect(value("Engineering", "AI spend")).toMatchObject({
    "Current period": 18122.11,
    "Previous period": 15999.12,
  });
  expect(value("Engineering", "Post-release defects")).toMatchObject({ "Current period": 6, "Previous period": 8 });
});

it("leaves unmeasured metrics out instead of exporting zero", () => {
  expect(value("Operations", "Merged PRs")).toBeUndefined();
  expect(value("Operations", "AI tokens")).toBeUndefined();
});
