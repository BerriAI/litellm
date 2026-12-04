"use client";

import { ArrowLeft, ArrowRight } from "lucide-react";
import Image from "next/image";
import { type ReactNode, useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { productNames } from "@/i18n/untranslated/productNames";
import { cn } from "@/lib/cva.config";
import wordmark from "../../../public/assets/logos/litellm_logo_dark.png";
import type { WrappedSummary } from "./WrappedDialog";

const styles = {
  scale: { background: "bg-[#3824be] text-white", ink: "#ff92cd", glyph: "#ffb341" },
  momentum: { background: "bg-[#ff80b4] text-[#3e146e]", ink: "#4823b4", glyph: "#ffda58" },
  portfolio: { background: "bg-[#d8f55c] text-[#222467]", ink: "#3534ba", glyph: "#fc72b8" },
  efficiency: { background: "bg-[#ffab40] text-[#511347]", ink: "#a01f75", glyph: "#7628d9" },
} as const;

type Chapter = keyof typeof styles;
type Beat = { key: Chapter; headline: string; value: string; detail: string; notes?: readonly string[] };

export function WrappedArt({ chapter }: { chapter: Chapter }) {
  const { ink, glyph } = styles[chapter];
  return (
    <svg
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 h-full w-full"
      viewBox="0 0 780 540"
      preserveAspectRatio="xMidYMid slice"
    >
      <path
        fill={ink}
        d={
          chapter === "momentum"
            ? "M465 540 780 208V540ZM650 36l130 96v54l-37 39-137-99Z"
            : "M726-55C573 4 543 121 588 202s157 123 130 229c-15 55-91 92-161 129h223V-55Z"
        }
      />
      <path fill={glyph} d="M685 226 704 293 773 312 704 331 685 400 666 331 596 312 666 293Z" />
      <circle cx="749" cy="210" r="14" fill={glyph} />
      <circle cx="608" cy="389" r="9" fill={glyph} />
    </svg>
  );
}

function useBeats(summary: WrappedSummary, metric: "tokens" | "spend", metricValue: string): Beat[] {
  const { t, i18n } = useTranslation();
  const compact = new Intl.NumberFormat(i18n.language, { notation: "compact", maximumFractionDigits: 1 });
  const decimal = new Intl.NumberFormat(i18n.language, { maximumFractionDigits: 1 });
  const percent = new Intl.NumberFormat(i18n.language, { style: "percent" });
  const month = new Intl.DateTimeFormat(i18n.language, { month: "long", timeZone: "UTC" });
  const date = new Intl.DateTimeFormat(i18n.language, { month: "short", day: "numeric", timeZone: "UTC" });
  const formatMonth = (monthNumber: number) => month.format(new Date(Date.UTC(2000, monthNumber - 1, 1)));
  const {
    growth,
    breakout_multiple: breakout,
    longest_streak_days: streak,
    top_model_share: modelShare,
  } = summary.insights ?? {};
  const tool = summary.insights?.top_ai_tool;
  const agent = summary.top_agents[0];
  const providers = summary.providers.filter(({ name }) => name !== null).length;
  const hasPortfolio = providers > 1 || summary.models_used > 1;
  const scale: Beat = {
    key: "scale",
    headline: t("usage.wrapped.story.scale.title"),
    value: metricValue,
    detail: t(metric === "tokens" ? "usage.wrapped.story.scale.tokens" : "usage.wrapped.story.scale.spend"),
    notes: [t("usage.wrapped.story.scale.requests", { value: compact.format(summary.total_requests) })],
  };
  if (summary.partial) return [scale];

  const momentumNotes = [
    breakout != null
      ? t("usage.wrapped.story.momentum.breakout", {
          value: decimal.format(breakout),
          date: date.format(new Date(`${summary.peak_day.date}T00:00:00Z`)),
        })
      : null,
    streak && streak >= 3 ? t("usage.wrapped.story.momentum.streak", { count: streak }) : null,
  ].filter((note) => note != null);
  const momentum: Beat | null =
    growth || momentumNotes.length
      ? {
          key: "momentum",
          headline: t("usage.wrapped.story.momentum.title"),
          value: growth ? t("usage.wrapped.story.multiple", { value: decimal.format(growth.multiple) }) : "",
          detail: growth
            ? t("usage.wrapped.story.momentum.growth", {
                first: formatMonth(growth.first_month),
                last: formatMonth(growth.last_month),
              })
            : momentumNotes[0] ?? "",
          notes: growth ? momentumNotes : momentumNotes.slice(1),
        }
      : null;
  const portfolio: Beat | null =
    hasPortfolio || tool || agent
      ? {
          key: "portfolio",
          headline: t("usage.wrapped.story.portfolio.title"),
          value: t(`usage.wrapped.levels.${summary.gateway_level}`),
          detail: t("usage.wrapped.story.portfolio.mix", { models: summary.models_used, providers }),
          notes: [
            modelShare != null && summary.top_model && summary.models_used > 1
              ? t("usage.wrapped.story.portfolio.loyalty", {
                  name: summary.top_model,
                  value: percent.format(modelShare),
                })
              : null,
            tool
              ? t("usage.wrapped.story.portfolio.tool", { name: tool.name, value: compact.format(tool.requests) })
              : null,
            agent
              ? t("usage.wrapped.story.portfolio.agent", { name: agent.name, value: compact.format(agent.requests) })
              : null,
          ].filter((note) => note != null),
        }
      : null;
  const savingsRate = summary.cache_savings / (summary.total_spend + summary.cache_savings);
  const efficiency: Beat | null =
    summary.cache_savings > 0 && summary.total_spend >= 0 && savingsRate >= 0.01
      ? {
          key: "efficiency",
          headline: t("usage.wrapped.story.efficiency.title"),
          value:
            metric === "spend"
              ? new Intl.NumberFormat(i18n.language, {
                  style: "currency",
                  currency: "USD",
                  notation: "compact",
                }).format(summary.cache_savings)
              : percent.format(savingsRate),
          detail: t(
            metric === "spend" ? "usage.wrapped.story.efficiency.spend" : "usage.wrapped.story.efficiency.tokens",
          ),
        }
      : null;
  return [scale, momentum, portfolio, efficiency].filter((beat) => beat !== null);
}

export function WrappedStory({
  summary,
  metric,
  metricValue,
  version,
  children,
}: {
  summary: WrappedSummary;
  metric: "tokens" | "spend";
  metricValue: string;
  version: string;
  children: ReactNode;
}) {
  const { t } = useTranslation();
  const [slide, setSlide] = useState(0);
  const beats = useBeats(summary, metric, metricValue);
  const current = Math.min(slide, beats.length);
  const beat = beats[current];
  return (
    <>
      {beat ? (
        <section
          key={beat.key}
          className={cn(
            "relative isolate flex min-h-[min(32rem,65dvh)] flex-col justify-center overflow-hidden p-6 pt-14 sm:p-10 sm:pt-14",
            styles[beat.key].background,
          )}
          aria-live="polite"
        >
          <WrappedArt chapter={beat.key} />
          <div className="relative max-w-[85%] motion-safe:animate-in motion-safe:fade-in motion-safe:slide-in-from-bottom-3 motion-safe:duration-500 sm:max-w-[76%]">
            <span className="inline-flex items-center gap-2 rounded-full bg-[#1c1043] px-3 py-1.5 text-xs font-bold tracking-widest text-white uppercase">
              <Image src={wordmark} alt={productNames.liteLLM} unoptimized className="h-3 w-auto" />
              <span aria-hidden="true">/</span> {summary.year}
            </span>
            <p className="mt-2 text-xs font-semibold">{t("usage.wrapped.release", { version })}</p>
            <h2 className="mt-5 text-2xl leading-none font-black tracking-tight sm:text-4xl">{beat.headline}</h2>
            {beat.value && (
              <p className="mt-3 text-[clamp(2.65rem,8vw,6.5rem)] leading-[0.91] font-black tracking-tighter [overflow-wrap:anywhere]">
                {beat.value}
              </p>
            )}
            <p className="mt-4 max-w-lg text-lg leading-tight font-bold sm:text-2xl">{beat.detail}</p>
            {beat.notes?.map((note) => (
              <p key={note} className="mt-2 max-w-lg text-sm font-semibold [overflow-wrap:anywhere] sm:text-base">
                {note}
              </p>
            ))}
            {summary.partial && <p className="mt-3 text-sm">{t("usage.wrapped.partial")}</p>}
          </div>
        </section>
      ) : (
        children
      )}
      <nav
        aria-label={t("usage.wrapped.story.navigation")}
        className="sticky bottom-0 z-sticky flex items-center justify-between gap-2 bg-[#121212] px-3 py-3 text-white sm:px-5"
      >
        <Button
          variant="ghost"
          className="hover:bg-white/15 hover:text-white"
          disabled={current === 0}
          onClick={() => setSlide(current - 1)}
          aria-label={t("usage.wrapped.story.previous")}
        >
          <ArrowLeft aria-hidden="true" />
        </Button>
        <div className="flex items-center gap-0.5">
          {[
            ...beats.map(({ key, headline }) => ({ key, headline })),
            { key: "share", headline: t("usage.wrapped.story.share") },
          ].map(({ key, headline }, index) => (
            <button
              type="button"
              key={key}
              aria-label={headline}
              aria-current={current === index ? "step" : undefined}
              className="grid size-8 cursor-pointer place-items-center rounded-full hover:bg-white/15 focus-visible:ring-2 focus-visible:ring-white"
              onClick={() => setSlide(index)}
            >
              <span className={cn("h-2 rounded-full", current === index ? "w-4 bg-[#d8f55c]" : "w-2 bg-[#ada8b3]")} />
            </button>
          ))}
        </div>
        <Button
          variant="ghost"
          className="hover:bg-white/15 hover:text-white"
          disabled={current === beats.length}
          onClick={() => setSlide(current + 1)}
          aria-label={t("usage.wrapped.story.next")}
        >
          <ArrowRight aria-hidden="true" />
        </Button>
      </nav>
    </>
  );
}
