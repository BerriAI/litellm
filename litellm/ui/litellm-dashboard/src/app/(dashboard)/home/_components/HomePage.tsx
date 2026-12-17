"use client";

import { useState, type ChangeEvent } from "react";
import { useQuery, type UseQueryResult } from "@tanstack/react-query";
import { fetchPtaxQuote, PTAX_SOURCE_URL } from "@/lib/http/ptax";
import { CalendarDays, ChartNoAxesCombined, House, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";
import { useQueryStates } from "nuqs";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { Button, buttonVariants } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { Segmented } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { uiHref } from "@/utils/uiHref";
import { useHomeUsage } from "./useHomeUsage";
import ConsumptionRanking from "./ConsumptionRanking";
import HomeActivityCharts from "./HomeActivityCharts";
import HomeMetrics from "./HomeMetrics";
import { homeDateRange, homePeriodParsers, parseHomeDay, PERIODS } from "./homePeriod";

export default function HomePage() {
  const { t, i18n } = useTranslation();
  const { isViewOnly } = useAuthorized();
  const [{ homeDays: period, homeDate: date }, setPeriod] = useQueryStates(homePeriodParsers);
  const [metric, setMetric] = useState<"tokens" | "spend" | "requests">("tokens");
  const [model, setModel] = useState<{ key: string; label: string } | null>(null);
  const [apiKey, setApiKey] = useState<{ key: string; label: string } | null>(null);
  const [currency, setCurrency] = useState<"USD" | "BRL">("USD");
  const [rate, setRate] = useState("");
  const [rateMode, setRateMode] = useState<"automatic" | "manual">("automatic");
  const quoteOptions = {
    queryKey: ["ptax", "USD-BRL", "closing"],
    queryFn: ({ signal }: { signal: AbortSignal }) => fetchPtaxQuote(new Date(), signal),
    enabled: currency === "BRL" && rateMode === "automatic",
    staleTime: 60 * 60 * 1000,
    refetchInterval: 60 * 60 * 1000,
    retry: 1,
  };
  const quote = useQuery(quoteOptions);
  const exchangeRate = rateMode === "automatic" ? quote.data?.rate ?? 0 : Number(rate.replace(",", "."));
  const validRate = Number.isFinite(exchangeRate) && exchangeRate > 0;
  const now = new Date();
  const range = homeDateRange(Number(period), date, now);
  const today = now.toISOString().slice(0, 10);
  const usage = useHomeUsage(range, model?.key ?? null, apiKey?.key ?? null);
  const number = new Intl.NumberFormat(i18n.language).format;
  const dateFormat = new Intl.DateTimeFormat(i18n.language, { dateStyle: "medium", timeZone: "UTC" });
  const displayDate = (value: string) => new Date(`${value}T00:00:00Z`);
  const displayedRange =
    range.start === range.end
      ? dateFormat.format(displayDate(range.start))
      : dateFormat.formatRange(displayDate(range.start), displayDate(range.end));
  const setDate = (value: string | null) => void setPeriod({ homeDate: value });
  const onDateChange = (event: ChangeEvent<HTMLInputElement>) => {
    const value = event.target.value;
    if (!value) return setDate(null);
    const selected = parseHomeDay(value, today);
    if (selected) setDate(selected);
  };
  const hasFilters = model !== null || apiKey !== null || date !== null;
  const canDisplayCost = currency === "USD" || validRate;
  const displayCost = new Intl.NumberFormat(i18n.language, { style: "currency", currency, maximumFractionDigits: 4 });
  const money = (value: number) =>
    canDisplayCost
      ? displayCost.format(value * (currency === "BRL" ? exchangeRate : 1))
      : t("home.consumption.rateUnavailable");
  const selectModel = (key: string, label: string) =>
    setModel((current) => (current?.key === key ? null : { key, label }));
  const selectKey = (key: string, label: string) =>
    setApiKey((current) => (current?.key === key ? null : { key, label }));
  const clearFilters = () => {
    setModel(null);
    setApiKey(null);
    setDate(null);
  };
  return (
    <>
      <PageHeader
        aside={
          !isViewOnly && (
            <a className={buttonVariants()} href={uiHref("api-keys?create=true")}>
              <Plus aria-hidden="true" />
              {t("home.page.createKey")}
            </a>
          )
        }
      >
        <PageHeaderTitle>
          <House />
          {t("home.consumption.title")}
        </PageHeaderTitle>
        <PageHeaderDescription className="flex items-center gap-2">
          <CalendarDays className="size-4 shrink-0" aria-hidden="true" />
          <span>{t("home.consumption.dateRange", { value: displayedRange })}</span>
        </PageHeaderDescription>
      </PageHeader>
      <div className="flex flex-wrap items-end justify-between gap-x-5 gap-y-3 rounded-xl border bg-card p-3.5">
        <div className="flex flex-wrap items-end gap-3">
          <div className="flex flex-col items-start gap-1.5">
            <span className="text-xs font-medium text-muted-foreground">{t("home.consumption.period")}</span>
            <Segmented
              label={t("home.consumption.period")}
              value={date ? "" : period}
              options={PERIODS.map((value) => ({ value, label: t("home.consumption.days", { count: Number(value) }) }))}
              onChange={(value) => {
                if (value) void setPeriod({ homeDays: value, homeDate: null });
              }}
            />
          </div>
          <label className="flex min-w-0 flex-col gap-1.5 text-xs font-medium text-muted-foreground">
            {t("home.consumption.selectDay")}
            <Input
              type="date"
              className="h-8 w-40 max-w-full text-foreground"
              min="0001-01-01"
              max={today}
              value={date ?? ""}
              onChange={onDateChange}
            />
          </label>
        </div>
        <div className="flex flex-wrap items-end gap-3">
          <div className="flex flex-col items-start gap-1.5">
            <span className="text-xs font-medium text-muted-foreground">{t("home.consumption.currency")}</span>
            <Segmented
              label={t("home.consumption.currency")}
              value={currency}
              options={[
                { value: "USD", label: "USD" },
                { value: "BRL", label: "BRL" },
              ]}
              onChange={setCurrency}
            />
          </div>
          {currency === "BRL" && (
            <Segmented
              label={t("home.consumption.rateMode")}
              value={rateMode}
              options={[
                { value: "automatic", label: t("home.consumption.automatic") },
                { value: "manual", label: t("home.consumption.manual") },
              ]}
              onChange={setRateMode}
            />
          )}
          {currency === "BRL" && rateMode === "manual" && (
            <label className="flex flex-col gap-1 text-sm">
              {t("home.consumption.exchangeRate")}
              <Input
                className="w-40"
                inputMode="decimal"
                value={rate}
                onChange={(event) => setRate(event.target.value)}
                aria-invalid={!validRate}
                aria-describedby="home-rate-note"
              />
            </label>
          )}
        </div>
      </div>
      {currency === "BRL" && (
        <div id="home-rate-note" className="flex flex-col gap-2 text-sm text-muted-foreground" aria-live="polite">
          {rateMode === "manual" && (
            <p>{t(validRate ? "home.consumption.rateNote" : "home.consumption.rateRequired")}</p>
          )}
          {rateMode === "automatic" && <AutomaticQuote quote={quote} />}
        </div>
      )}
      {hasFilters && (
        <div className="flex flex-wrap items-center gap-2" aria-label={t("home.consumption.activeFilters")}>
          <span className="text-sm text-muted-foreground">{t("home.consumption.activeFilters")}</span>
          {model && (
            <Button variant="outline" size="sm" onClick={() => setModel(null)}>
              {t("home.consumption.removeFilter", { value: model.label })}
            </Button>
          )}
          {apiKey && (
            <Button variant="outline" size="sm" onClick={() => setApiKey(null)}>
              {t("home.consumption.removeFilter", { value: apiKey.label })}
            </Button>
          )}
          {date && (
            <Button variant="outline" size="sm" onClick={() => setDate(null)}>
              {t("home.consumption.removeFilter", { value: date })}
            </Button>
          )}
          <Button variant="ghost" size="sm" onClick={clearFilters}>
            {t("home.consumption.clearFilters")}
          </Button>
        </div>
      )}
      {usage.failed && (
        <div role="alert" className="flex items-center justify-between gap-3 rounded-xl border p-4">
          <span className="text-destructive">{t("home.page.usageFailed")}</span>
          <Button variant="outline" onClick={usage.retry}>
            {t("home.page.retry")}
          </Button>
        </div>
      )}
      {!usage.failed && usage.loading && (
        <div role="status" aria-label={t("home.consumption.loading")}>
          <Skeleton className="h-64 w-full" />
        </div>
      )}
      {!usage.failed && !usage.loading && (
        <>
          <HomeMetrics totals={usage.totals} results={usage.results} number={number} money={money} />
          {usage.results.length > 0 ? (
            <>
              <HomeActivityCharts
                results={usage.results}
                number={number}
                money={canDisplayCost ? money : null}
                metric={metric}
                onMetricChange={setMetric}
                onSelectDate={(day) => setDate(day === date ? null : day)}
                onSelectKey={selectKey}
              />
              <div className="grid min-w-0 gap-4 xl:grid-cols-2">
                <ConsumptionRanking
                  results={usage.results}
                  dimension="models"
                  money={money}
                  selected={model?.key ?? null}
                  onSelect={selectModel}
                />
                <ConsumptionRanking
                  results={usage.results}
                  dimension="api_keys"
                  money={money}
                  selected={apiKey?.key ?? null}
                  onSelect={selectKey}
                />
              </div>
            </>
          ) : (
            <div className="grid min-h-52 place-content-center justify-items-center gap-3 rounded-xl border border-dashed text-center">
              <ChartNoAxesCombined className="size-6 text-muted-foreground" aria-hidden="true" />
              <p className="text-sm font-medium">{t("home.consumption.noUsage")}</p>
            </div>
          )}
          {usage.keysTruncated && (
            <p className="text-sm text-muted-foreground">{t("home.consumption.keysTruncated")}</p>
          )}
        </>
      )}
    </>
  );
}

function AutomaticQuote({ quote }: { quote: UseQueryResult<Awaited<ReturnType<typeof fetchPtaxQuote>>> }) {
  const { t, i18n } = useTranslation();
  return (
    <>
      {quote.isPending && <p role="status">{t("home.consumption.quoteLoading")}</p>}
      {quote.data && (
        <p>
          <a href={PTAX_SOURCE_URL} target="_blank" rel="noopener noreferrer" className="underline underline-offset-4">
            {t("home.consumption.quoteSource")}
          </a>
          {" · "}
          {t("home.consumption.quoteValue", {
            rate: new Intl.NumberFormat(i18n.language, { minimumFractionDigits: 4, maximumFractionDigits: 6 }).format(
              quote.data.rate,
            ),
            date: new Intl.DateTimeFormat(i18n.language, {
              dateStyle: "short",
              timeZone: "America/Sao_Paulo",
            }).format(new Date(quote.data.publishedAt)),
          })}
        </p>
      )}
      {quote.isError && (
        <p role="alert" className="text-destructive">
          {t("home.consumption.quoteFailed")}
        </p>
      )}
      <p>{t("home.consumption.automaticNote")}</p>
      <Button
        className="self-start"
        variant="outline"
        size="sm"
        disabled={quote.isFetching}
        onClick={() => void quote.refetch()}
      >
        {t("home.consumption.refreshQuote")}
      </Button>
    </>
  );
}
