"use client";

import { useTranslation } from "react-i18next";
import { formatCompactUsd } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import { Panel } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { uiHref } from "@/utils/uiHref";
import type { OptimizeItem } from "./spendInsightsApi";

const optimizeAction = (item: OptimizeItem): { labelKey: "routerSettings" | "viewLogs"; href: string } | null => {
  if (item.kind === "routine_on_expensive_model")
    return { labelKey: "routerSettings", href: uiHref("router-settings") };
  if (item.kind === "low_cache_hit_rate") {
    const query = item.team_id ? `?team_id=${encodeURIComponent(item.team_id)}` : "";
    return { labelKey: "viewLogs", href: `${uiHref("logs")}${query}` };
  }
  return null;
};

export function SavingsPanel({ items }: { items: readonly OptimizeItem[] }) {
  const { t } = useTranslation();
  if (items.length === 0) return null;
  return (
    <Panel title={t("lensSpendInsights.optimize.title")}>
      <ul className="divide-y divide-border/60">
        {items.map((item) => {
          const action = optimizeAction(item);
          return (
            <li key={`${item.kind}-${item.title}`} className="flex items-start justify-between gap-4 py-3">
              <div className="min-w-0">
                <p className="text-sm font-medium">{item.title}</p>
                <p className="mt-0.5 text-sm text-muted-foreground">{item.detail}</p>
              </div>
              <div className="flex shrink-0 flex-col items-end gap-1">
                <span className="text-sm font-medium text-success tabular-nums">
                  {t("lensSpendInsights.optimize.save", { amount: formatCompactUsd(item.monthly_savings) })}
                </span>
                {action && (
                  <a className="text-xs text-primary hover:underline" href={action.href}>
                    {t(`lensSpendInsights.optimize.${action.labelKey}`)}
                  </a>
                )}
              </div>
            </li>
          );
        })}
      </ul>
    </Panel>
  );
}
