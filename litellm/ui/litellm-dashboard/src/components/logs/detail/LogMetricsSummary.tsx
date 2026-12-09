import { useTranslation } from "react-i18next";
import { formatNumberWithCommas } from "@/utils/dataUtils";
import type { LogEntry } from "../types";
import { TokenFlow } from "./TokenFlow";

export function LogMetricsSummary({ log }: { log: LogEntry }) {
  const { t } = useTranslation();
  const metadata = log.metadata;
  const rawInput =
    metadata?.additional_usage_values?.prompt_tokens_details?.text_tokens ??
    metadata?.usage_object?.prompt_tokens_details?.text_tokens;
  const inputTokens = rawInput == null ? undefined : Number(rawInput);
  const showInputOutput = log.call_type === "anthropic_messages" && Number.isFinite(inputTokens);

  return (
    <dl className="mt-4 grid grid-cols-2 gap-3 border-t border-border pt-4 text-sm @min-[28rem]/log-header:grid-cols-4">
      {showInputOutput ? (
        <>
          <Metric label={t("logs.detail.metrics.inputTokens")}>{formatNumberWithCommas(inputTokens!)}</Metric>
          <Metric label={t("logs.detail.metrics.outputTokens")}>{formatNumberWithCommas(log.completion_tokens)}</Metric>
        </>
      ) : (
        <Metric label={t("logs.detail.metrics.tokens")} wide>
          <TokenFlow prompt={log.prompt_tokens} completion={log.completion_tokens} total={log.total_tokens} />
        </Metric>
      )}
      <Metric label={t("logs.detail.metrics.cost")}>${formatNumberWithCommas(log.spend || 0, 8)}</Metric>
      <Metric label={t("logs.detail.metrics.duration")}>
        {log.request_duration_ms != null ? (log.request_duration_ms / 1000).toFixed(3) : "-"}
        {t("logs.detail.metrics.secondsSuffix")}
      </Metric>
    </dl>
  );
}

function Metric({ label, children, wide = false }: { label: string; children: React.ReactNode; wide?: boolean }) {
  return (
    <div className={wide ? "col-span-2 min-w-0" : "min-w-0"}>
      <dt className="mb-1 text-xs text-muted-foreground">{label}</dt>
      <dd className="m-0 break-words font-medium tabular-nums">{children}</dd>
    </div>
  );
}
