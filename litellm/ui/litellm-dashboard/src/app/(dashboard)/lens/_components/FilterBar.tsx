"use client";

import { Bot, Link2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import { providerForModel } from "@/app/(dashboard)/usage/_components/components/overview/modelProvider";
import { Logo } from "@/components/molecules/logo/Logo";
import { ProviderLogo } from "@/components/molecules/models/ProviderLogo";
import AdvancedDatePicker from "@/components/shared/advanced_date_picker";
import type { RelativeTimeOption } from "@/components/shared/date_range_presets";
import { Button } from "@/components/ui/button";
import { copyToClipboard } from "@/utils/dataUtils";
import { clientEntry, OTHER_CLIENT, OUTSIDE_GATEWAY_CLIENT } from "./clientCatalog";
import { FilterMenu, type FilterOption } from "./FilterMenu";
import { hasFacets, type InsightsFilters, shareLink } from "./insightsFilters";
import { type Facet, type FacetOption, FACETS, type InsightsSource, type Period } from "./insightsTypes";
import { addDays, monthToDate } from "./periods";

const LOGO = "size-4 shrink-0 rounded-[3px]";

const localDate = (day: string): Date => {
  const [year, month, date] = day.split("-").map(Number);
  return new Date(year, month - 1, date);
};

const dayOf = (date: Date): string =>
  [date.getFullYear(), date.getMonth() + 1, date.getDate()].map((part) => String(part).padStart(2, "0")).join("-");

const presetsEnding = (today: string): readonly RelativeTimeOption[] => {
  const range = ({ start, end }: Period) => ({ from: localDate(start), to: localDate(end) });
  return [
    {
      label: "shared.dateRangePresets.monthToDate",
      shortLabel: "MTD",
      settingValue: "month_to_date",
      getValue: () => range(monthToDate(today)),
    },
    {
      label: "shared.dateRangePresets.last7Days",
      shortLabel: "7d",
      settingValue: "last_7_days",
      getValue: () => range({ start: addDays(today, -6), end: today }),
    },
    {
      label: "shared.dateRangePresets.last30Days",
      shortLabel: "30d",
      settingValue: "last_30_days",
      getValue: () => range({ start: addDays(today, -29), end: today }),
    },
  ];
};

export function FilterBar({ source, filters }: { source: InsightsSource; filters: InsightsFilters }) {
  const { t } = useTranslation();
  const { period } = source.report;
  const { facetOptions } = source;
  const notConnected = facetOptions ? undefined : t("lensSpendInsights.unavailable.notConnected");
  const isFiltered = filters.period !== null || hasFacets(filters.facets);

  const decorate = (facet: Facet, option: FacetOption): FilterOption => {
    if (facet === "model") {
      const provider = providerForModel(option.value);
      return { ...option, icon: provider ? <ProviderLogo provider={provider} className={LOGO} /> : undefined };
    }
    if (facet !== "client") return option;
    const client = clientEntry(option.value);
    return {
      ...option,
      label: option.value === OTHER_CLIENT ? t("lensSpendInsights.filters.otherClient") : option.label,
      icon: client?.logo ? (
        <Logo src={client.logo} label={client.label} className={LOGO} />
      ) : (
        <Bot className="size-4 text-muted-foreground" />
      ),
      ...(option.value === OUTSIDE_GATEWAY_CLIENT && {
        disabled: true,
        note: t("lensSpendInsights.filters.outsideGateway"),
      }),
    };
  };

  return (
    <div role="group" aria-label={t("lensSpendInsights.filters.label")} className="flex flex-wrap items-center gap-2">
      <AdvancedDatePicker
        compact
        label=""
        align="left"
        showTimeRange={false}
        className="w-full sm:w-64"
        value={{ from: localDate(period.start), to: localDate(period.end) }}
        presets={presetsEnding(source.today)}
        onValueChange={({ from, to }) => {
          if (from && to) filters.setPeriod({ start: dayOf(from), end: dayOf(to) });
        }}
      />
      {FACETS.map((facet) => (
        <FilterMenu
          key={facet}
          label={t(`lensSpendInsights.filters.facets.${facet}`)}
          options={(facetOptions?.[facet] ?? []).map((option) => decorate(facet, option))}
          selected={filters.facets[facet]}
          onChange={(values) => filters.setFacet(facet, values)}
          disabledReason={notConnected}
        />
      ))}
      {isFiltered && (
        <Button variant="ghost" onClick={filters.clear}>
          {t("lensSpendInsights.filters.clear")}
        </Button>
      )}
      <Button
        variant="outline"
        className="sm:ml-auto"
        title={t("lensSpendInsights.filters.shareHint")}
        onClick={() =>
          void copyToClipboard(shareLink(window.location.href, period), t("lensSpendInsights.filters.linkCopied"))
        }
      >
        <Link2 aria-hidden="true" />
        {t("lensSpendInsights.filters.share")}
      </Button>
    </div>
  );
}
