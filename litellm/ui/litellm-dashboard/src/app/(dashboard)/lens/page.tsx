"use client";

import { Aperture, Undo2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { BetaLabel } from "@/components/BetaBadge";
import { EmbeddedLens } from "@/components/lens/EmbeddedLens";
import { useKeepOpenedLensView, useLensView } from "@/components/lens/lensView";
import { sessionAuthHeaderName } from "@/components/lens/sessionAuthHeader";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/cva.config";
import type { LensCredentials } from "@/lib/http/lensWorkspace";
import { decodeToken } from "@/utils/jwtUtils";
import { insightsFont } from "./_components/font";
import styles from "./_components/insights.module.css";
import { useInsightsFilters, useInsightsSelection } from "./_components/insightsFilters";
import { ShareButton } from "./_components/ShareButton";
import { SpendInsights } from "./_components/SpendInsights";
import { useInsightsSource } from "./_components/useInsightsSource";

function InsightsView({ onOldMode }: { onOldMode: () => void }) {
  const { t } = useTranslation();
  const filters = useInsightsFilters();
  const selection = useInsightsSelection();
  const state = useInsightsSource(filters.period, filters.facets, selection.row);
  const source = state.status === "ready" ? state.source : null;
  const actions = (
    <>
      {source && <ShareButton period={source.report.period} />}
      <Button variant="outline" size="sm" onClick={onOldMode}>
        <Undo2 aria-hidden="true" />
        {t("lensSpendInsights.views.goToOld")}
      </Button>
    </>
  );
  return (
    <div className={cn(insightsFont.className, styles.theme, "tabular-nums")}>
      <PageHeader className="px-4 pt-6 pb-4 sm:px-8" aside={actions}>
        <PageHeaderTitle>
          <Aperture aria-hidden="true" />
          {t("lensSpendInsights.title")} <BetaLabel />
        </PageHeaderTitle>
        <PageHeaderDescription>{t("lensSpendInsights.beta")}</PageHeaderDescription>
        {source?.isDemo && (
          <PageHeaderDescription className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <Badge variant="outline">{t("lensSpendInsights.demo.badge")}</Badge>
            {t("lensSpendInsights.demo.notice")}
          </PageHeaderDescription>
        )}
      </PageHeader>
      <div className="px-4 pb-8 sm:px-8">
        <SpendInsights state={state} filters={filters} selection={selection} />
      </div>
    </div>
  );
}

function OldModeView({ credentials, onNewMode }: { credentials: LensCredentials; onNewMode: () => void }) {
  const { t } = useTranslation();
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex shrink-0 justify-end border-b px-4 py-2">
        <Button variant="outline" size="sm" onClick={onNewMode}>
          {t("lensSpendInsights.views.tryInsights")} <BetaLabel />
        </Button>
      </div>
      <div className="min-h-0 flex-1">
        <EmbeddedLens {...credentials} />
      </div>
    </div>
  );
}

export default function LensPage() {
  const { token, isLoading, isAuthorized } = useAuthorized();
  useKeepOpenedLensView();
  const [view, setView] = useLensView();
  if (isLoading || !isAuthorized) return null;
  const session: Record<string, unknown> | null = decodeToken(token);
  const accessToken = session?.key;
  if (typeof accessToken !== "string" || !accessToken.trim()) return null;
  if (view === "insights") return <InsightsView onOldMode={() => setView("traces")} />;
  const credentials = { accessToken, headerName: sessionAuthHeaderName(session) };
  return <OldModeView credentials={credentials} onNewMode={() => setView("insights")} />;
}
