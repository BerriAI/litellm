"use client";

import Image from "next/image";
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { ProviderLogo } from "@/components/molecules/models/ProviderLogo";
import { getProviderLogoAndName } from "@/components/provider_info_helpers";
import { Button, buttonVariants } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { cn } from "@/lib/cva.config";
import type { components } from "@/lib/http/schema";
import monogram from "../../../public/assets/logos/litellm_monogram_dark.svg";

export type WrappedSummary = components["schemas"]["WrappedSummary"];
type WrappedMetric = "tokens" | "spend";

const palette = ["#d4ff3f", "#ff52b4", "#cbb8ff", "#ff6b1f", "#8190ff", "#77e5ff", "#f3f1ea"] as const;
const heatColors = ["#232323", "#1e4d22", "#25a038", "#2fd14a", "#86ff8f"] as const;
const dayMs = 86_400_000;
const levelLabels = {
  active: "usage.wrapped.levels.active",
  single_model: "usage.wrapped.levels.single_model",
  multi_model: "usage.wrapped.levels.multi_model",
  multi_provider: "usage.wrapped.levels.multi_provider",
} as const;

function dateInYear(year: number, month: string, day: string) {
  return new Date(`${String(year).padStart(4, "0")}-${month}-${day}T00:00:00Z`);
}

function RankedUsage({
  entries,
  title,
  format,
}: {
  entries: WrappedSummary["top_agents"];
  title: string;
  format: Intl.NumberFormat;
}) {
  if (!entries.length) return null;
  return (
    <div className="min-w-0 rounded-xl bg-[#161616] p-2.5">
      <p className="font-mono text-[11px] font-bold tracking-wider uppercase">{title}</p>
      <ol className="mt-1.5 space-y-1">
        {entries.map(({ name, requests }) => (
          <li key={name} className="flex items-baseline justify-between gap-2 text-xs">
            <span className="min-w-0 font-bold [overflow-wrap:anywhere]">{name}</span>
            <span className="shrink-0 font-mono text-[#c5c2b9]">{format.format(requests)}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

function WrappedCard({
  summary,
  version,
  handle,
  gateway,
  metric,
  metricValue,
}: {
  summary: WrappedSummary;
  version: string;
  handle: string;
  gateway?: string;
  metric: WrappedMetric;
  metricValue: string;
}) {
  const { t, i18n } = useTranslation();
  const compact = new Intl.NumberFormat(i18n.language, { notation: "compact", maximumFractionDigits: 1 });
  const money = new Intl.NumberFormat(i18n.language, { style: "currency", currency: "USD", notation: "compact" });
  const percent = new Intl.NumberFormat(i18n.language, { style: "percent", maximumFractionDigits: 1 });
  const month = new Intl.DateTimeFormat(i18n.language, { month: "short", timeZone: "UTC" });
  const peakDateFormat = new Intl.DateTimeFormat(i18n.language, { month: "short", day: "numeric", timeZone: "UTC" });
  const weekdays = t("usage.wrapped.weekdays", { returnObjects: true });
  const maxMonth = Math.max(1, ...summary.monthly_requests);
  const maxDay = Math.max(1, ...summary.daily_requests.map((day) => day.requests));
  const dailyRequests = new Map(summary.daily_requests.map(({ date, requests }) => [date, requests]));
  const start = dateInYear(summary.year, "01", "01");
  const end = dateInYear(summary.year, "12", "31");
  const offset = (start.getUTCDay() + 6) % 7;
  const daysInYear = (end.getTime() - start.getTime()) / dayMs + 1;
  const peak = new Date(`${summary.peak_day.date}T00:00:00Z`);
  const showCache = metric === "spend" && summary.cache_savings > 0;
  const topProvider = summary.providers[0]?.name;
  const tile = "min-w-0 rounded-2xl p-3.5 text-[#0b0b0b]";
  const label = "font-mono text-[11px] font-bold tracking-wider uppercase";

  return (
    <article className="w-full rounded-[22px] border border-[#282828] bg-[#0b0b0b] p-4 text-[#f3f1ea] sm:p-5">
      <div className="mb-3.5 flex items-center gap-4">
        <Image
          src={monogram}
          alt=""
          width={80}
          height={80}
          unoptimized
          className="size-20 shrink-0 rounded-2xl bg-[#2f3dff]"
        />
        <div className="min-w-0">
          <p className="text-4xl leading-none font-black tracking-tight">
            {t("usage.wrapped.cardTitle", { year: String(summary.year) })}
          </p>
          <p className="mt-2 break-words font-mono text-xs">
            {`@${handle}`}
            {gateway && ` · ${gateway}`}
          </p>
        </div>
      </div>
      {summary.partial && <p className="mb-2 text-xs text-[#c5c2b9]">{t("usage.wrapped.partial")}</p>}
      <div className="grid grid-cols-[1.25fr_1fr] gap-2.5">
        <div className={cn(tile, "bg-[#d4ff3f]")}>
          <p className={label}>{t("usage.wrapped.requests")}</p>
          <p className="mt-1 text-3xl leading-none font-black tracking-tight sm:text-4xl">
            {compact.format(summary.total_requests)}
          </p>
          <div className="mt-3 flex h-9 items-end gap-1" role="img" aria-label={t("usage.wrapped.monthlyRequests")}>
            {summary.monthly_requests.map((requests, index) => {
              const name = month.format(dateInYear(summary.year, String(index + 1).padStart(2, "0"), "01"));
              return (
                <span
                  key={name}
                  title={`${name}: ${compact.format(requests)}`}
                  className="min-w-0 flex-1 rounded-sm bg-[#191d0d]"
                  style={{ height: `${(100 * requests) / maxMonth}%` }}
                />
              );
            })}
          </div>
        </div>
        <div className={cn(tile, "bg-[#ff52b4]")}>
          <p className={label}>{t(metric === "tokens" ? "usage.wrapped.tokens" : "usage.wrapped.totalSpend")}</p>
          <p className="mt-1 text-3xl leading-none font-black tracking-tight sm:text-4xl">{metricValue}</p>
          <p className="mt-2 text-xs font-bold">{t("usage.wrapped.routed")}</p>
        </div>
      </div>
      <div className={cn("mt-2.5 grid gap-2.5", showCache ? "grid-cols-3" : "grid-cols-2")}>
        <div className={cn(tile, "bg-[#cbb8ff]")}>
          <p className={label}>{t("usage.wrapped.topModel")}</p>
          <p className="mt-2 text-sm leading-tight font-black [overflow-wrap:anywhere] sm:text-base">
            {summary.top_model ?? t("usage.wrapped.unattributed")}
          </p>
        </div>
        <div className={cn(tile, "bg-[#ff6b1f]")}>
          <p className={label}>{t("usage.wrapped.peakDay")}</p>
          <p className="mt-2 text-lg leading-tight font-black">{peakDateFormat.format(peak)}</p>
          <p className="mt-1 text-xs font-bold">
            {t("usage.wrapped.requestCount", {
              count: summary.peak_day.requests,
              formatted: compact.format(summary.peak_day.requests),
            })}
          </p>
        </div>
        {showCache && (
          <div className={cn(tile, "bg-[#2f3dff] text-white")}>
            <p className={label}>{t("usage.wrapped.cacheSaved")}</p>
            <p className="mt-2 text-lg leading-tight font-black">{money.format(summary.cache_savings)}</p>
          </div>
        )}
      </div>
      <div className="mt-3.5 flex items-baseline justify-between gap-2">
        <p className={label}>{t("usage.wrapped.providers")}</p>
        <p className="min-w-0 text-right text-base font-black [overflow-wrap:anywhere]">
          {topProvider ? getProviderLogoAndName(topProvider).displayName : t("usage.wrapped.unattributed")}
        </p>
      </div>
      <div className="mt-1.5 flex h-3 gap-px overflow-hidden rounded-full" aria-hidden>
        {summary.providers.map(({ name, percent: share }, index) => (
          <span key={name ?? ""} style={{ flex: share, backgroundColor: palette[index % palette.length] }} />
        ))}
      </div>
      <ul className="mt-2 flex flex-wrap gap-x-3 gap-y-1 font-mono text-[10px]">
        {summary.providers.map(({ name, percent: share }, index) => {
          const displayName = name ? getProviderLogoAndName(name).displayName : t("usage.wrapped.unattributed");
          return (
            <li key={name ?? ""} className="flex min-w-0 items-center gap-1.5 [overflow-wrap:anywhere]">
              <span
                className="size-2 shrink-0 rounded-xs"
                style={{ backgroundColor: palette[index % palette.length] }}
              />
              {name && (
                <ProviderLogo
                  provider={name}
                  className="size-5 shrink-0 rounded-sm bg-white p-0.5 text-black object-contain dark:bg-white! dark:[filter:none]!"
                />
              )}
              <span>
                {displayName} {percent.format(share / 100)}
              </span>
            </li>
          );
        })}
      </ul>
      <dl className="mt-3 grid grid-cols-2 gap-2">
        <div className="rounded-xl bg-[#161616] p-2.5">
          <dt className={label}>{t("usage.wrapped.modelsUsed")}</dt>
          <dd className="mt-1 text-lg font-black">{compact.format(summary.models_used)}</dd>
        </div>
        <div className="rounded-xl bg-[#161616] p-2.5">
          <dt className={label}>{t("usage.wrapped.busiestWeekday")}</dt>
          <dd className="mt-1 text-lg font-black">
            {weekdays[summary.busiest_weekday as keyof typeof weekdays] ?? summary.busiest_weekday}
          </dd>
        </div>
      </dl>
      {Boolean(summary.top_agents.length || summary.top_clients.length) && (
        <div className="mt-2.5 grid auto-cols-fr grid-flow-col gap-2">
          <RankedUsage entries={summary.top_agents} title={t("usage.wrapped.topAgents")} format={compact} />
          <RankedUsage entries={summary.top_clients} title={t("usage.wrapped.topClients")} format={compact} />
        </div>
      )}
      <div className="mt-3 flex items-center justify-between gap-2 rounded-xl border border-[#f3f1ea] px-3 py-2">
        <span className={label}>{t("usage.wrapped.gatewayLevel")}</span>
        <strong className="text-right text-base font-black">{t(levelLabels[summary.gateway_level])}</strong>
      </div>
      <div
        role="img"
        aria-label={t("usage.wrapped.dailyRequests")}
        className="mt-3 grid grid-flow-col grid-rows-7 gap-0.5"
        style={{ gridTemplateColumns: `repeat(${Math.ceil((daysInYear + offset) / 7)}, minmax(0, 1fr))` }}
      >
        {Array.from({ length: daysInYear + offset }, (_, index) => {
          if (index < offset) return <span key={`pad-${index}`} />;
          const day = new Date(start.getTime() + (index - offset) * dayMs).toISOString().slice(0, 10);
          const requests = dailyRequests.get(day) ?? 0;
          return (
            <span
              key={day}
              title={`${day}: ${compact.format(requests)}`}
              className="aspect-square rounded-[1px]"
              style={{ backgroundColor: heatColors[Math.ceil(4 * Math.sqrt(requests / maxDay))] }}
            />
          );
        })}
      </div>
      <footer className="mt-3 flex items-center justify-between gap-2 font-mono text-[10px]">
        <span className="flex items-center gap-1.5">
          <Image src={monogram} alt="" width={18} height={18} unoptimized className="rounded bg-[#2f3dff]" />
          {t("usage.wrapped.open")}
        </span>
        <span className="text-[#aaa8a1]">
          {t("usage.wrapped.version", { version })} · {summary.year}
        </span>
      </footer>
    </article>
  );
}

export function WrappedDialog({
  open,
  onOpenChange,
  summary,
  version,
  handle,
  gateway,
  releaseUrl,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  summary: WrappedSummary;
  version: string;
  handle: string;
  gateway?: string;
  releaseUrl?: string;
}) {
  const { t, i18n } = useTranslation();
  const card = useRef<HTMLDivElement>(null);
  const [metric, setMetric] = useState<WrappedMetric>("tokens");
  const [saving, setSaving] = useState(false);
  const [exportFailed, setExportFailed] = useState(false);
  const compact = new Intl.NumberFormat(i18n.language, { notation: "compact", maximumFractionDigits: 1 });
  const money = new Intl.NumberFormat(i18n.language, { style: "currency", currency: "USD", notation: "compact" });
  const metricValue = metric === "tokens" ? compact.format(summary.total_tokens) : money.format(summary.total_spend);
  const shareText = t(metric === "tokens" ? "usage.wrapped.share.tokensText" : "usage.wrapped.share.spendText", {
    year: String(summary.year),
    requests: compact.format(summary.total_requests),
    value: metricValue,
  });
  const shareCaption = encodeURIComponent(`${shareText} https://www.litellm.ai/`);
  const shareButton = cn(buttonVariants(), "h-9 gap-2 text-white");
  const metricButton =
    "flex-1 text-[#c5c2b9] hover:bg-[#262626] hover:text-white aria-pressed:bg-[#f3f1ea] aria-pressed:text-[#0b0b0b] aria-pressed:hover:bg-white aria-pressed:hover:text-[#0b0b0b]";

  async function download() {
    if (!card.current) return;
    setSaving(true);
    setExportFailed(false);
    try {
      const { toPng } = await import("html-to-image");
      const link = document.createElement("a");
      link.download = `litellm-wrapped-${summary.year}.png`;
      link.href = await toPng(card.current, { backgroundColor: "#0b0b0b", pixelRatio: 2 });
      link.click();
    } catch {
      setExportFailed(true);
    } finally {
      setSaving(false);
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        showCloseButton={false}
        overlayClassName="bg-black/65 backdrop-blur-[3px]"
        className="max-h-[calc(100dvh-2rem)] max-w-[min(100%-2rem,52rem)] gap-5 overflow-y-auto rounded-[28px] bg-[#121212] p-4 text-[#f3f1ea] ring-[#353535] sm:max-w-[min(100%-2rem,52rem)] sm:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] sm:p-6"
      >
        <div ref={card} className="self-start">
          <WrappedCard
            summary={summary}
            version={version}
            handle={handle}
            gateway={gateway}
            metric={metric}
            metricValue={metricValue}
          />
        </div>
        <div className="flex flex-col items-start gap-3 sm:py-2">
          <span className="rounded-full bg-[#d4ff3f] px-3 py-1 font-mono text-xs font-bold text-[#0b0b0b] uppercase">
            {t("usage.wrapped.release", { version })}
          </span>
          <DialogTitle className="text-3xl leading-tight font-black tracking-tight">
            {t("usage.wrapped.title", { year: String(summary.year) })}
          </DialogTitle>
          <DialogDescription className="text-[#c5c2b9]">{t("usage.wrapped.description")}</DialogDescription>
          <ToggleGroup
            aria-label={t("usage.wrapped.metric.label")}
            className="mt-1 w-full rounded-lg border border-[#383838] bg-[#0b0b0b] p-1"
            value={[metric]}
            onValueChange={([value]) => {
              if (value === "tokens" || value === "spend") setMetric(value);
            }}
          >
            <ToggleGroupItem value="tokens" className={metricButton}>
              {t("usage.wrapped.tokens")}
            </ToggleGroupItem>
            <ToggleGroupItem value="spend" className={metricButton}>
              {t("usage.wrapped.metric.spend")}
            </ToggleGroupItem>
          </ToggleGroup>
          <div className="grid w-full gap-2 md:grid-cols-2">
            <a
              className={cn(shareButton, "bg-[#0a66c2] hover:bg-[#0855a2]")}
              href={`https://www.linkedin.com/feed/?shareActive=true&text=${shareCaption}`}
              target="_blank"
              rel="noreferrer"
            >
              <svg aria-hidden="true" viewBox="0 0 16 16" fill="currentColor">
                <path d="M0 1.15C0 .515.526 0 1.175 0h13.65C15.474 0 16 .515 16 1.15v13.7c0 .635-.526 1.15-1.175 1.15H1.175C.526 16 0 15.485 0 14.85zM4.943 13.394V6.169H2.542v7.225zM3.743 5.182c.837 0 1.358-.554 1.358-1.248-.015-.709-.52-1.248-1.342-1.248S2.4 3.226 2.4 3.934c0 .694.521 1.248 1.327 1.248zm4.908 8.212V9.359c0-.216.016-.432.08-.586.173-.432.568-.879 1.232-.879.869 0 1.216.662 1.216 1.634v3.866h2.401V9.25c0-2.22-1.184-3.252-2.764-3.252-1.274 0-1.845.7-2.165 1.193v.025h-.016l.016-.025V6.169h-2.4c.03.678 0 7.225 0 7.225z" />
              </svg>
              {t("usage.wrapped.share.linkedIn")}
            </a>
            <a
              className={cn(shareButton, "border-[#555] bg-black hover:bg-[#262626]")}
              href={`https://x.com/intent/post?text=${shareCaption}`}
              target="_blank"
              rel="noreferrer"
            >
              <svg aria-hidden="true" viewBox="0 0 24 24" fill="currentColor">
                <path d="M18.901 1.153h3.68l-8.04 9.19L24 22.846h-7.406l-5.8-7.584-6.64 7.584H.47l8.6-9.835L0 1.154h7.594l5.243 6.932zM17.61 20.644h2.039L6.488 3.24H4.3z" />
              </svg>
              {t("usage.wrapped.share.x")}
            </a>
          </div>
          <Button
            variant="outline"
            className="w-full border-[#555] bg-transparent text-[#f3f1ea] hover:bg-[#262626] hover:text-white"
            disabled={saving}
            onClick={() => void download()}
          >
            {t(saving ? "usage.wrapped.downloading" : "usage.wrapped.download")}
          </Button>
          {exportFailed && <p role="alert">{t("usage.wrapped.downloadFailed")}</p>}
          {releaseUrl && (
            <a href={releaseUrl} target="_blank" rel="noreferrer" className="mt-1 underline underline-offset-4">
              {t("usage.wrapped.releaseNotes")}
            </a>
          )}
          <Button
            variant="outline"
            className="mt-auto w-full border-[#555] bg-transparent text-[#f3f1ea] hover:bg-[#262626] hover:text-white"
            onClick={() => onOpenChange(false)}
          >
            {t("usage.wrapped.close")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
