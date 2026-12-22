import type { TFunction } from "i18next";
import Papa from "papaparse";
import { downloadBlob } from "@/components/EntityUsageExport/utils";
import type { SpendInsights } from "./spendInsightsApi";
import type { Subject } from "./spendInsightsData";

type Value = number | null | undefined;
type Row = Record<string, string | number>;

const cell = (value: Value): string | number => (value == null ? "" : Number(value.toFixed(2)));

export const insightsReport = (data: SpendInsights, subjects: readonly Subject[], t: TFunction): Row[] => {
  const { outcomes } = data;
  const line = (scope: string, metric: string, current: Value, previous?: Value): Row[] =>
    current == null
      ? []
      : [
          {
            [t("lensSpendInsights.export.scope")]: scope,
            [t("lensSpendInsights.export.metric")]: metric,
            [t("lensSpendInsights.export.current")]: cell(current),
            [t("lensSpendInsights.export.previous")]: cell(previous),
          },
        ];
  return subjects.flatMap((subject) => {
    const measured = outcomes?.team_id === subject.id ? outcomes : undefined;
    return [
      ...line(subject.name, t("lensSpendInsights.kpis.aiSpend"), subject.spend, measured?.previous.spend),
      ...line(subject.name, t("lensSpendInsights.teams.sessions"), subject.sessions),
      ...line(subject.name, t("lensSpendInsights.kpis.mergedPrs"), subject.mergedPrs, measured?.previous.merged_prs),
      ...line(
        subject.name,
        t("lensSpendInsights.kpis.aiTokens"),
        measured?.total_tokens,
        measured?.previous.total_tokens,
      ),
      ...line(
        subject.name,
        t("lensSpendInsights.kpis.cycleTimeHours"),
        measured?.median_cycle_hours,
        measured?.previous.median_cycle_hours,
      ),
      ...line(
        subject.name,
        t("lensSpendInsights.kpis.defects"),
        measured?.post_release_defects,
        measured?.previous.post_release_defects,
      ),
    ];
  });
};

export const downloadReport = (rows: readonly Row[], isDemo: boolean): void =>
  downloadBlob(
    new Blob([Papa.unparse([...rows], { escapeFormulae: true })], { type: "text/csv;charset=utf-8;" }),
    `lens-spend-insights${isDemo ? "-demo" : ""}.csv`,
  );
