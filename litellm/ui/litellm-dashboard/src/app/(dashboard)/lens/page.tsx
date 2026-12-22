"use client";

import { Aperture } from "lucide-react";
import { useTranslation } from "react-i18next";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { Segmented } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { EmbeddedLens } from "@/components/lens/EmbeddedLens";
import { type LensView, useLensView } from "@/components/lens/lensView";
import { sessionAuthHeaderName } from "@/components/lens/sessionAuthHeader";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/cva.config";
import { decodeToken } from "@/utils/jwtUtils";
import { insightsFont } from "./_components/font";
import styles from "./_components/insights.module.css";
import { useInsightsFilters, useInsightsSelection } from "./_components/insightsFilters";
import { SpendInsights } from "./_components/SpendInsights";
import { useInsightsSource } from "./_components/useInsightsSource";

function Notice({ children }: { children: React.ReactNode }) {
  return <p className="rounded-lg border bg-card px-4 py-3 text-sm text-muted-foreground">{children}</p>;
}

function InsightsView({ viewSwitch }: { viewSwitch: React.ReactNode }) {
  const { t } = useTranslation();
  const filters = useInsightsFilters();
  const selection = useInsightsSelection();
  const state = useInsightsSource(filters.period, filters.facets, selection.row);
  const isDemo = state.status === "ready" && state.source.isDemo;
  return (
    <div className={cn(insightsFont.className, styles.theme, "tabular-nums")}>
      <LensHeader viewSwitch={viewSwitch}>
        <PageHeaderDescription className="flex flex-wrap items-center gap-x-2 gap-y-1">
          {isDemo && <Badge variant="outline">{t("lensSpendInsights.demo.badge")}</Badge>}
          {isDemo ? t("lensSpendInsights.demo.notice") : t("lensSpendInsights.description")}
        </PageHeaderDescription>
      </LensHeader>
      <div className="px-4 pb-8 sm:px-8">
        <SpendInsights state={state} filters={filters} selection={selection} />
      </div>
    </div>
  );
}

function LensHeader({ viewSwitch, children }: { viewSwitch: React.ReactNode; children?: React.ReactNode }) {
  const { t } = useTranslation();
  return (
    <PageHeader className="px-4 pt-6 pb-4 sm:px-8" aside={viewSwitch}>
      <PageHeaderTitle>
        <Aperture aria-hidden="true" />
        {t("lensSpendInsights.title")}
      </PageHeaderTitle>
      {children}
    </PageHeader>
  );
}

function TracesView({ accessToken, headerName }: { accessToken: string; headerName: string }) {
  const { t } = useTranslation();
  const notice = (
    <div className="px-6 pb-6">
      <Notice>{t("lensSpendInsights.tracesUnconfigured")}</Notice>
    </div>
  );
  return <EmbeddedLens accessToken={accessToken} headerName={headerName} unconfigured={notice} />;
}

export default function LensPage() {
  const { t } = useTranslation();
  const { token, isLoading, isAuthorized } = useAuthorized();
  const [view, setView] = useLensView();
  if (isLoading || !isAuthorized) return null;
  const session: Record<string, unknown> | null = decodeToken(token);
  const accessToken = session?.key;
  if (typeof accessToken !== "string" || !accessToken.trim()) return null;
  const headerName = sessionAuthHeaderName(session);
  const options: readonly { value: LensView; label: string }[] = [
    { value: "insights", label: t("lensSpendInsights.views.insights") },
    { value: "traces", label: t("lensSpendInsights.views.traces") },
  ];
  const viewSwitch = (
    <Segmented label={t("lensSpendInsights.views.label")} value={view} options={options} onChange={setView} />
  );
  return (
    <div className="flex h-full min-h-0 flex-col">
      {view === "traces" ? (
        <>
          <LensHeader viewSwitch={viewSwitch} />
          <TracesView accessToken={accessToken} headerName={headerName} />
        </>
      ) : (
        <InsightsView viewSwitch={viewSwitch} />
      )}
    </div>
  );
}
