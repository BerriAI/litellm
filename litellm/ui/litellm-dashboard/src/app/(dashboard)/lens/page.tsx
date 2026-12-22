"use client";

import { useState } from "react";
import { useTranslation } from "react-i18next";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { Segmented } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { EmbeddedLens } from "@/components/lens/EmbeddedLens";
import { type LensView, useLensView } from "@/components/lens/lensView";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { decodeToken } from "@/utils/jwtUtils";
import { SpendInsights } from "./_components/SpendInsights";
import { useSpendInsights } from "./_components/spendInsightsApi";
import { insightsWindow } from "./_components/spendInsightsData";

function Notice({ children }: { children: React.ReactNode }) {
  return <p className="rounded-lg border bg-card px-4 py-3 text-sm text-muted-foreground">{children}</p>;
}

function InsightsView() {
  const { t } = useTranslation();
  const [range] = useState(() => insightsWindow(new Date()));
  const { data, isLoading, isError } = useSpendInsights(range);
  if (isError) return <Notice>{t("lensSpendInsights.unavailable")}</Notice>;
  return <SpendInsights data={data} loading={isLoading} range={range} />;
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
  const configuredHeader = session?.auth_header_name;
  const headerName =
    typeof configuredHeader === "string" && configuredHeader.trim() ? configuredHeader : "Authorization";
  const options: readonly { value: LensView; label: string }[] = [
    { value: "insights", label: t("lensSpendInsights.views.insights") },
    { value: "traces", label: t("lensSpendInsights.views.traces") },
  ];
  return (
    <div className="flex h-full min-h-0 flex-col">
      <PageHeader
        className="px-6 pt-6 pb-4"
        aside={
          <Segmented label={t("lensSpendInsights.views.label")} value={view} options={options} onChange={setView} />
        }
      >
        <PageHeaderTitle>{t("lensSpendInsights.title")}</PageHeaderTitle>
        {view === "insights" && <PageHeaderDescription>{t("lensSpendInsights.window")}</PageHeaderDescription>}
      </PageHeader>
      {view === "traces" ? (
        <TracesView accessToken={accessToken} headerName={headerName} />
      ) : (
        <div className="px-6 pb-6">
          <InsightsView />
        </div>
      )}
    </div>
  );
}
