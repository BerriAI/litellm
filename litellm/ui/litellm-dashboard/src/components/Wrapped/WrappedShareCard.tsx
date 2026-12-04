import Image from "next/image";
import { useTranslation } from "react-i18next";
import { ProviderLogo } from "@/components/molecules/models/ProviderLogo";
import { getProviderLogoAndName } from "@/components/provider_info_helpers";
import { productNames } from "@/i18n/untranslated/productNames";
import wordmark from "../../../public/assets/logos/litellm_logo_dark.png";
import type { WrappedSummary } from "./WrappedDialog";
import { WrappedArt } from "./WrappedStory";

export function WrappedShareCard({
  summary,
  metric,
  metricValue,
}: {
  summary: WrappedSummary;
  metric: "tokens" | "spend";
  metricValue: string;
}) {
  const { t, i18n } = useTranslation();
  const money = new Intl.NumberFormat(i18n.language, { style: "currency", currency: "USD", notation: "compact" });
  const models = summary.top_models?.length
    ? summary.top_models.map(({ name }) => name)
    : [summary.top_model].filter((name) => name != null);
  const providers = summary.providers.filter(({ name }) => name !== null).slice(0, 5);
  const tool = summary.insights?.top_ai_tool;
  const growth = summary.insights?.growth;
  const decimal = new Intl.NumberFormat(i18n.language, { maximumFractionDigits: 1 });
  const tileLabel = "text-xs font-bold tracking-wide uppercase";
  return (
    <article className="overflow-hidden rounded-2xl bg-[#e0f477] text-[#2e1766]">
      <header className="relative isolate min-h-44 overflow-hidden bg-[#3824be] p-5 text-white sm:p-6">
        <WrappedArt chapter="scale" />
        <div className="relative max-w-[80%]">
          <Image src={wordmark} alt={productNames.liteLLM} unoptimized loading="eager" className="mb-4 h-6 w-auto" />
          <p className="text-5xl leading-none font-black tracking-tighter sm:text-6xl">
            {t("usage.wrapped.cardTitle", { year: String(summary.year) })}
          </p>
          <p className="mt-2 text-sm font-bold tracking-widest text-[#ffb6dc] uppercase">
            {t("usage.wrapped.story.card.kicker")}
          </p>
        </div>
      </header>
      {summary.partial && <p className="px-5 pt-3 text-sm font-semibold">{t("usage.wrapped.partial")}</p>}
      <div className="grid grid-cols-2 gap-3 px-5 py-4 sm:px-6">
        <section>
          <h3 className={tileLabel}>{t("usage.wrapped.story.card.models")}</h3>
          {models.length ? (
            <ol className="mt-2 list-decimal space-y-1.5 ps-5 text-sm font-bold [overflow-wrap:anywhere]">
              {models.slice(0, 5).map((name) => (
                <li key={name}>{name}</li>
              ))}
            </ol>
          ) : (
            <p className="mt-2 text-sm">{t("usage.wrapped.unattributed")}</p>
          )}
        </section>
        <section>
          <h3 className={tileLabel}>{t("usage.wrapped.story.card.providers")}</h3>
          {providers.length ? (
            <ol className="mt-2 list-decimal space-y-1.5 ps-5 text-sm font-bold">
              {providers.map(
                ({ name }) =>
                  name && (
                    <li key={name}>
                      <span className="inline-flex min-w-0 items-center gap-1.5 align-top [overflow-wrap:anywhere]">
                        <ProviderLogo
                          provider={name}
                          className="size-4 shrink-0 rounded-sm bg-white p-0.5 text-black object-contain dark:bg-white! dark:[filter:none]!"
                        />
                        {getProviderLogoAndName(name).displayName}
                      </span>
                    </li>
                  ),
              )}
            </ol>
          ) : (
            <p className="mt-2 text-sm">{t("usage.wrapped.unattributed")}</p>
          )}
        </section>
      </div>
      <div className="grid grid-cols-2 gap-3 bg-[#ff9bcc] px-5 py-4 sm:px-6">
        <div>
          <p className={tileLabel}>
            {t(metric === "tokens" ? "usage.wrapped.story.card.tokens" : "usage.wrapped.totalSpend")}
          </p>
          <p className="text-4xl leading-none font-black tracking-tighter [overflow-wrap:anywhere] sm:text-5xl">
            {metricValue}
          </p>
          {metric === "spend" && summary.cache_savings > 0 && (
            <p className="mt-2 text-xs font-bold">
              {t("usage.wrapped.cacheSaved")} <span>{money.format(summary.cache_savings)}</span>
            </p>
          )}
        </div>
        {tool ? (
          <div>
            <p className={tileLabel}>{t("usage.wrapped.story.card.tool")}</p>
            <p className="text-2xl leading-none font-black [overflow-wrap:anywhere]">{tool.name}</p>
          </div>
        ) : (
          growth && (
            <div>
              <p className={tileLabel}>{t("usage.wrapped.story.card.momentum")}</p>
              <p className="text-2xl leading-none font-black">
                {t("usage.wrapped.story.multiple", { value: decimal.format(growth.multiple) })}
              </p>
            </div>
          )
        )}
      </div>
      <footer className="flex items-center justify-between bg-[#3824be] px-5 py-2 text-xs font-bold tracking-wide text-white sm:px-6">
        <span>{t("usage.wrapped.open")}</span>
        <span>{summary.year}</span>
      </footer>
    </article>
  );
}
