"use client";

import { useTranslation } from "react-i18next";
import { Badge } from "@/components/ui/badge";
import { uiHref } from "@/utils/uiHref";
import { useSpendInsights } from "./spendInsightsApi";
import { labeledShares, spendUsd, taskShares } from "./spendInsightsData";
import { lowerFirst, useTaskLabel } from "./useTaskLabel";

const isoDay = (date: Date) => date.toISOString().slice(0, 10);

export function LensSpendTeaser({ startTime, endTime }: { startTime: Date | null; endTime: Date | null }) {
  const { t } = useTranslation();
  const taskLabel = useTaskLabel();
  const range = startTime && endTime ? { start_date: isoDay(startTime), end_date: isoDay(endTime) } : null;
  const { data, isDemo } = useSpendInsights(range);
  const topTasks = data ? labeledShares(taskShares(data)).slice(0, 3) : [];
  if (!data || topTasks.length === 0) return null;
  const teaser = topTasks
    .map((row) =>
      t("lensSpendInsights.teaser.share", { share: Math.round(row.share), task: lowerFirst(taskLabel(row.task)) }),
    )
    .join(" · ");
  return (
    <a
      href={uiHref("lens")}
      className="flex flex-wrap items-center justify-between gap-2 rounded-xl border bg-card px-5 py-3 text-sm hover:bg-muted/40"
    >
      <span>
        {isDemo && (
          <Badge variant="outline" className="mr-2">
            {t("lensSpendInsights.demo.badge")}
          </Badge>
        )}
        <span className="font-medium">
          {t("lensSpendInsights.teaser.question", { spend: spendUsd(data.total_spend) })}
        </span>{" "}
        <span className="text-muted-foreground">{teaser}</span>
      </span>
      <span className="font-medium text-primary">{t("lensSpendInsights.teaser.open")}</span>
    </a>
  );
}
