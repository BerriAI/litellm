"use client";

import { Link2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { copyToClipboard } from "@/utils/dataUtils";
import { shareLink } from "./insightsFilters";
import type { Period } from "./insightsTypes";

export function ShareButton({ period }: { period: Period }) {
  const { t } = useTranslation();
  return (
    <Button
      variant="outline"
      size="sm"
      title={t("lensSpendInsights.filters.shareHint")}
      onClick={() =>
        void copyToClipboard(shareLink(window.location.href, period), t("lensSpendInsights.filters.linkCopied"))
      }
    >
      <Link2 aria-hidden="true" />
      {t("lensSpendInsights.filters.share")}
    </Button>
  );
}
