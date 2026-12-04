"use client";

import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Button, buttonVariants } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { cn } from "@/lib/cva.config";
import type { components } from "@/lib/http/schema";
import { WrappedShareCard } from "./WrappedShareCard";
import { WrappedStory } from "./WrappedStory";

export type WrappedSummary = components["schemas"]["WrappedSummary"];
type WrappedMetric = "tokens" | "spend";

export function WrappedDialog({
  open,
  onOpenChange,
  summary,
  version,
  releaseUrl,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  summary: WrappedSummary;
  version: string;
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
      link.href = await toPng(card.current, { backgroundColor: "#3824be", pixelRatio: 2 });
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
        className="max-h-[calc(100dvh-2rem)] max-w-[min(100%-2rem,52rem)] gap-0 overflow-y-auto rounded-3xl bg-[#121212] p-0 text-[#f3f1ea] ring-[#353535] sm:max-w-[min(100%-2rem,52rem)]"
      >
        <DialogTitle className="sr-only">{t("usage.wrapped.title", { year: String(summary.year) })}</DialogTitle>
        <DialogDescription className="sr-only">{t("usage.wrapped.description")}</DialogDescription>
        <Button
          variant="ghost"
          className="absolute end-3 top-3 z-raised bg-[#19122b] text-white hover:bg-[#392b54]"
          onClick={() => onOpenChange(false)}
        >
          {t("usage.wrapped.close")}
        </Button>
        <WrappedStory summary={summary} metric={metric} metricValue={metricValue} version={version}>
          <div className="grid gap-6 bg-[#24164b] p-4 pt-14 sm:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] sm:p-6 sm:pt-14">
            <div ref={card} className="self-start overflow-hidden rounded-2xl">
              <WrappedShareCard summary={summary} metric={metric} metricValue={metricValue} />
            </div>
            <div className="flex flex-col items-start gap-3 sm:py-2">
              <h2 className="text-4xl leading-none font-black tracking-tight">{t("usage.wrapped.story.share")}</h2>
              <p className="text-[#e8ddf7]">{t("usage.wrapped.story.shareDescription")}</p>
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
            </div>
          </div>
        </WrappedStory>
      </DialogContent>
    </Dialog>
  );
}
