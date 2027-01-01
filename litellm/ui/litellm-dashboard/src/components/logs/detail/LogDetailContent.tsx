import { copyToClipboard } from "@/utils/dataUtils";
import { useState } from "react";
import { Check, ChevronDown, ChevronRight, CircleAlert, Copy, Info } from "lucide-react";
import { useRequestLogTimeZone } from "../request/RequestLogTimeZone";
import moment from "moment";
import type { ParseKeys } from "i18next";
import { useTranslation } from "react-i18next";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { LogEntry } from "../types";
import { formatNumberWithCommas } from "@/utils/dataUtils";
import { PROMPT_CACHE_CREATION_TOOLTIP, PROMPT_CACHE_READ_TOOLTIP } from "@/utils/promptCacheUsage";
import GuardrailViewer from "./sections/GuardrailViewer/GuardrailViewer";
import EvalViewer from "./sections/EvalViewer/EvalViewer";
import {
  getBatchIdFromRequestId,
  getBatchModels,
  getBatchRequestCounts,
  getReasoningTokens,
  isBatchCallType,
} from "../batchLogUtils";
import { CostBreakdownViewer } from "./sections/CostBreakdownViewer";
import { ConfigInfoMessage } from "./sections/ConfigInfoMessage";
import { VectorStoreViewer } from "./sections/VectorStoreViewer";
import { CREDENTIAL_LABELS, KUBERNETES_POD_ROUTING_LABELS } from "../constants";
import { TruncatedValue } from "./TruncatedValue";
import { CustomerSection } from "./CustomerSection";
import { TokenFlow } from "./TokenFlow";
import { JsonViewer } from "./JsonViewer";
import { RoutingDecisionCard, type RoutingCardView, type RoutingDecision } from "./RoutingDecisionCard";
import { formatRoutingDuration, resolveRoutingTiming } from "./routingTiming";
import {
  formatData,
  checkHasMessages,
  checkHasResponse,
  normalizeGuardrailEntries,
  calculateTotalMaskedEntities,
  getGuardrailLabel,
  checkHasVectorStoreData,
} from "./utils";
import { ToolsSection } from "./sections/ToolsSection";
import { PrettyMessagesView } from "./PrettyMessagesView";
import { ClassifierAuditView } from "./ClassifierAuditView";
import { AUTOROUTER_CLASSIFIER_ORIGIN } from "./ClassifyTag";

export interface LogDetailContentProps {
  logEntry: LogEntry;
  /** When true, log details (messages/response) are still being lazy-loaded. */
  isLoadingDetails?: boolean;
  accessToken?: string | null;
  userEmail?: string;
  fallbackClassifierDurationMs?: number | null;
  fallbackClassifierModel?: string;
}

/**
 * The scrollable detail content for a single log entry.
 * Renders request details, metrics, cost breakdown, request/response,
 * guardrails, vector store data, and metadata.
 *
 * Designed to be placed inside LogDetailsDrawer's right panel so it can
 * be reused for both single-log and session-mode views.
 */
export function LogDetailContent({
  logEntry,
  isLoadingDetails = false,
  accessToken,
  userEmail,
  fallbackClassifierDurationMs,
  fallbackClassifierModel,
}: LogDetailContentProps) {
  const { t } = useTranslation();
  const [routingViewState, setRoutingViewState] = useState<{ requestId: string; view: RoutingCardView }>({
    requestId: logEntry.request_id,
    view: "details",
  });
  const routingView: RoutingCardView =
    routingViewState.requestId === logEntry.request_id ? routingViewState.view : "details";
  const setRoutingView = (view: RoutingCardView) => setRoutingViewState({ requestId: logEntry.request_id, view });

  const metadata = logEntry.metadata || {};
  const routingDecision = metadata?.routing_decision as RoutingDecision | undefined;
  const routingTiming = resolveRoutingTiming({
    decision: routingDecision,
    modelDurationMs: logEntry.request_duration_ms,
    fallbackClassifierDurationMs,
  });
  const showTotalDuration = routingView === "timeline" && routingTiming.totalDurationMs !== null;
  const podRouting = metadata.kubernetes_pod_routing;
  const hasError = metadata.status === "failure";
  const errorInfo = hasError ? metadata.error_information : null;
  const isClassifier =
    metadata.internal_call_origin === AUTOROUTER_CLASSIFIER_ORIGIN &&
    ["completion", "acompletion", "responses", "aresponses"].includes(logEntry.call_type);
  const rawRequest = formatData(logEntry.proxy_server_request || logEntry.messages);
  const hasClassifierAudit =
    isClassifier && (rawRequest?.classifier_input != null || rawRequest?.originating_request_masked != null);

  const hasMessages = checkHasMessages(logEntry.messages);
  const hasResponse = checkHasResponse(logEntry.response);
  // Don't show "missing data" warning while details are still loading
  const missingData = !hasMessages && !hasResponse && !hasError && !isLoadingDetails;

  // Guardrail data
  const guardrailInfo = metadata?.guardrail_information;
  const guardrailEntries = normalizeGuardrailEntries(guardrailInfo);
  const hasGuardrailData = guardrailEntries.length > 0;
  const totalMaskedEntities = calculateTotalMaskedEntities(guardrailEntries);
  const primaryGuardrailLabel = getGuardrailLabel(guardrailEntries, t);

  // LLM Judge data
  const evalInfo = metadata?.eval_information;
  const hasEvalData = evalInfo != null;

  // Vector store data
  const hasVectorStoreData = checkHasVectorStoreData(metadata);

  const getFormattedResponse = () => {
    if (hasError && errorInfo) {
      return {
        error: {
          message: errorInfo.error_message || t("logs.detail.content.errorFallback"),
          type: errorInfo.error_class || "error",
          code: errorInfo.error_code || "unknown",
          param: null,
          ...(errorInfo.provider_specific_fields && Object.keys(errorInfo.provider_specific_fields).length > 0
            ? { provider_specific_fields: errorInfo.provider_specific_fields }
            : {}),
        },
        ...(hasResponse ? { response: formatData(logEntry.response) } : {}),
      };
    }
    return formatData(logEntry.response);
  };

  return (
    <div className="px-6 pt-6">
      {/* Error Alert */}
      {hasError && errorInfo && (
        <div
          role="alert"
          className="mb-6 flex items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/5 p-3 text-sm"
        >
          <CircleAlert className="size-4 shrink-0 text-destructive" />
          <div>
            <div className="font-medium text-destructive">{t("logs.detail.content.requestFailed")}</div>
            <ErrorDescription errorInfo={errorInfo} />
          </div>
        </div>
      )}

      {/* Tags */}
      {logEntry.request_tags && Object.keys(logEntry.request_tags).length > 0 && (
        <TagsSection tags={logEntry.request_tags} />
      )}

      {/* Request Details */}
      <div className="bg-card rounded-lg shadow-sm w-full max-w-full overflow-hidden mb-6">
        <Card size="sm" className="mb-0">
          <CardHeader>
            <CardTitle>{t("logs.detail.content.requestDetails")}</CardTitle>
          </CardHeader>
          <CardContent>
            <DescriptionList>
              <DescriptionItem label={t("logs.detail.content.model")}>{logEntry.model}</DescriptionItem>
              <DescriptionItem label={t("logs.detail.content.provider")}>
                {logEntry.custom_llm_provider || "-"}
              </DescriptionItem>
              <DescriptionItem label={t("logs.detail.content.callType")}>{logEntry.call_type}</DescriptionItem>
              {logEntry.user && (
                <DescriptionItem label={t("logs.detail.content.user")}>
                  <UserIdentity userId={logEntry.user} email={userEmail} />
                </DescriptionItem>
              )}
              <DescriptionItem label={t("logs.detail.content.modelId")}>
                <TruncatedValue value={logEntry.model_id} />
              </DescriptionItem>
              <DescriptionItem label={t("logs.detail.content.apiBase")}>
                <TruncatedValue value={logEntry.api_base} maxWidth={200} />
              </DescriptionItem>
              {podRouting && typeof podRouting === "object" && (
                <DescriptionItem label={t("logs.detail.content.pod")}>
                  {podRouting.pod_ip}
                  {" · "}
                  {Object.hasOwn(KUBERNETES_POD_ROUTING_LABELS, podRouting.selection) &&
                    t(KUBERNETES_POD_ROUTING_LABELS[podRouting.selection])}
                  {" · "}
                  {t("logs.detail.content.podCount", { count: podRouting.pod_count })}
                </DescriptionItem>
              )}
              {logEntry.requester_ip_address && (
                <DescriptionItem label={t("logs.detail.content.ipAddress")}>
                  {logEntry.requester_ip_address}
                </DescriptionItem>
              )}
              {typeof logEntry.metadata?.used_client_oauth_token === "boolean" && (
                <DescriptionItem label={t("logs.detail.content.credential")}>
                  {t(CREDENTIAL_LABELS[String(logEntry.metadata.used_client_oauth_token)])}
                </DescriptionItem>
              )}
              {hasGuardrailData && (
                <DescriptionItem label={t("logs.detail.content.guardrail")}>
                  <GuardrailLabel label={primaryGuardrailLabel} maskedCount={totalMaskedEntities} />
                </DescriptionItem>
              )}
            </DescriptionList>
          </CardContent>
        </Card>
      </div>

      {/* Batch Results */}
      {isBatchCallType(logEntry.call_type) && <BatchResultsSection logEntry={logEntry} metadata={metadata} />}

      {/* Routing */}
      <RoutingDecisionCard
        decision={routingDecision}
        modelDurationMs={logEntry.request_duration_ms}
        fallbackClassifierDurationMs={fallbackClassifierDurationMs}
        fallbackClassifierModel={fallbackClassifierModel}
        view={routingView}
        onViewChange={setRoutingView}
      />

      {/* Metrics */}
      <MetricsSection
        logEntry={logEntry}
        metadata={metadata}
        totalDurationMs={showTotalDuration ? routingTiming.totalDurationMs : null}
      />

      <CustomerSection metadata={metadata} endUser={logEntry.end_user} />

      {/* Cost Breakdown */}
      <CostBreakdownViewer
        costBreakdown={metadata?.cost_breakdown}
        totalSpend={logEntry.spend ?? 0}
        promptTokens={logEntry.prompt_tokens}
        completionTokens={logEntry.completion_tokens}
        cacheHit={logEntry.cache_hit}
        rawInputTokens={metadata?.additional_usage_values?.prompt_tokens_details?.text_tokens}
        cacheReadTokens={metadata?.additional_usage_values?.cache_read_input_tokens}
        cacheCreationTokens={metadata?.additional_usage_values?.cache_creation_input_tokens}
      />

      {/* Tools */}
      <ToolsSection log={logEntry} />

      {/* Configuration Info Message */}
      {missingData && (
        <div className="mb-6">
          <ConfigInfoMessage show={missingData} />
        </div>
      )}

      {/* Request/Response JSON */}
      {isLoadingDetails ? (
        <div className="bg-card rounded-lg shadow-sm w-full max-w-full overflow-hidden mb-6 p-8 text-center">
          <UiLoadingSpinner className="inline-block size-5" />
          <div className="mt-2 text-muted-foreground">{t("logs.detail.content.loadingDetails")}</div>
        </div>
      ) : null}
      {!isLoadingDetails && hasClassifierAudit && (
        <ClassifierAuditView request={rawRequest} response={getFormattedResponse()} />
      )}
      {!isLoadingDetails && !hasClassifierAudit && (
        <RequestResponseSection
          hasResponse={hasResponse}
          hasError={hasError}
          getRawRequest={() => rawRequest}
          getFormattedResponse={getFormattedResponse}
          logEntry={logEntry}
        />
      )}

      {/* Guardrail Data */}
      {hasGuardrailData && (
        <div id="guardrail-section">
          <GuardrailViewer
            data={guardrailInfo}
            accessToken={accessToken ?? null}
            logEntry={{
              request_id: logEntry.request_id,
              user: logEntry.user,
              model: logEntry.model,
              startTime: logEntry.startTime,
              metadata: logEntry.metadata,
            }}
          />
        </div>
      )}

      {/* LLM Judge Results */}
      {hasEvalData && <EvalViewer data={evalInfo} />}

      {/* Vector Store Data */}
      {hasVectorStoreData && <VectorStoreViewer data={metadata.vector_store_request_metadata} />}

      {/* Metadata */}
      {logEntry.metadata && Object.keys(logEntry.metadata).length > 0 && (
        <MetadataSection metadata={logEntry.metadata} />
      )}

      {/* Bottom spacing */}
      <div className="h-6" />
    </div>
  );
}

// ============================================================================
// Helper Components
// ============================================================================

function DescriptionList({ children }: { children: React.ReactNode }) {
  return <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-sm">{children}</div>;
}

function DescriptionItem({ label, children }: { label: React.ReactNode; children: React.ReactNode }) {
  return (
    <div className="flex min-w-0 flex-wrap items-start gap-x-2 gap-y-0.5">
      <span className="shrink-0 text-muted-foreground after:content-[':']">{label}</span>
      <span className="min-w-0 break-words">{children}</span>
    </div>
  );
}

function CopyButton({
  getText,
  label,
  disabled = false,
}: {
  getText: () => string;
  label: string;
  disabled?: boolean;
}) {
  const [copied, setCopied] = useState(false);
  const { t } = useTranslation();

  const handleCopy = async () => {
    if (await copyToClipboard(getText())) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1200);
    }
  };

  return (
    <Button
      variant="ghost"
      size="icon-sm"
      onClick={handleCopy}
      disabled={disabled}
      aria-label={copied ? t("logs.detail.content.copied") : label}
    >
      {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
    </Button>
  );
}

function ErrorDescription({ errorInfo }: { errorInfo: any }) {
  const { t } = useTranslation();
  return (
    <div>
      {errorInfo.error_code && (
        <div>
          <span className="font-semibold">{t("logs.detail.content.errorCode")}</span> {errorInfo.error_code}
        </div>
      )}
      {errorInfo.error_message && (
        <div>
          <span className="font-semibold">{t("logs.detail.content.errorMessage")}</span> {errorInfo.error_message}
        </div>
      )}
      {errorInfo.provider_specific_fields && Object.keys(errorInfo.provider_specific_fields).length > 0 && (
        <div className="mt-2">
          <span className="font-semibold">{t("logs.detail.content.providerSpecificFields")}</span>
          <pre className="mt-1 max-h-48 overflow-auto rounded bg-muted/60 p-2 font-mono text-xs whitespace-pre-wrap break-all">
            {JSON.stringify(errorInfo.provider_specific_fields, null, 2)}
          </pre>
        </div>
      )}
    </div>
  );
}

function TagsSection({ tags }: { tags: Record<string, any> }) {
  const { t } = useTranslation();
  return (
    <div className="bg-card rounded-lg shadow-sm w-full max-w-full overflow-hidden p-4 mb-6">
      <span className="mb-2 block text-[16px] font-semibold">{t("logs.detail.content.tags")}</span>
      <div className="flex flex-wrap items-center gap-2">
        {Object.entries(tags).map(([key, value]) => (
          <Badge key={key} variant="outline">
            {key}: {String(value)}
          </Badge>
        ))}
      </div>
    </div>
  );
}

function UserIdentity({ userId, email }: { userId: string; email?: string }) {
  if (!email || email === userId) return <TruncatedValue value={userId} />;
  return (
    <span className="inline-flex items-center gap-2">
      <span>{email}</span>
      <TruncatedValue value={userId} />
    </span>
  );
}

function GuardrailLabel({ label, maskedCount }: { label: string; maskedCount: number }) {
  const { t } = useTranslation();
  const handleClick = () => {
    const el = document.getElementById("guardrail-section");
    if (el) el.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <span className="inline-flex items-center gap-2">
      <a onClick={handleClick} className="cursor-pointer">
        {label}
      </a>
      {maskedCount > 0 && (
        <Badge variant="secondary">{t("logs.detail.content.maskedCount", { count: maskedCount })}</Badge>
      )}
    </span>
  );
}

/**
 * Uncached input token count (billable non-cache prompt text), aligned with Cost Breakdown "Input".
 * Same sources as CostBreakdownViewer rawInputTokens.
 */
function getUncachedInputTextTokens(metadata: Record<string, any>): number | undefined {
  const raw =
    metadata?.additional_usage_values?.prompt_tokens_details?.text_tokens ??
    metadata?.usage_object?.prompt_tokens_details?.text_tokens;
  if (raw === undefined || raw === null) return undefined;
  const n = Number(raw);
  return Number.isFinite(n) ? n : undefined;
}

const RESPONSE_CACHE_TOOLTIP: ParseKeys = "logs.detail.metrics.responseCacheTooltip";
const RESPONSE_CACHE_DOCS_URL = "https://docs.litellm.ai/docs/proxy/caching";
const CACHE_KEY_TOOLTIP: ParseKeys = "logs.detail.metrics.cacheKeyTooltip";
const PROMPT_CACHE_DOCS_URL = "https://docs.litellm.ai/docs/completion/prompt_caching";

function MetricLabel({ label, tooltip, docsUrl }: { label: string; tooltip: string; docsUrl: string }) {
  const { t } = useTranslation();
  return (
    <span className="inline-flex items-center gap-1">
      {label}
      <TooltipProvider>
        <Tooltip>
          <TooltipTrigger
            render={
              <span
                role="img"
                aria-label={t("logs.detail.metrics.infoLabel", { label })}
                className="inline-flex text-muted-foreground"
              />
            }
          >
            <Info className="size-3.5" />
          </TooltipTrigger>
          <TooltipContent>
            {tooltip}{" "}
            <a href={docsUrl} target="_blank" rel="noreferrer" className="underline">
              {t("logs.detail.metrics.docs")}
            </a>
          </TooltipContent>
        </Tooltip>
      </TooltipProvider>
    </span>
  );
}

/**
 * Aggregate per-request outcomes for a batch cost row: batch id, success/failure counts
 * from the parsed output and error files, and the models the batch actually ran on.
 */
function BatchResultsSection({ logEntry, metadata }: { logEntry: LogEntry; metadata: Record<string, unknown> }) {
  const { t } = useTranslation();
  const counts = getBatchRequestCounts(metadata);
  const batchId = getBatchIdFromRequestId(logEntry.request_id);
  const batchModels = getBatchModels(metadata);
  if (!counts && !batchId && !batchModels) return null;

  return (
    <div className="bg-card rounded-lg shadow-sm w-full max-w-full overflow-hidden mb-6">
      <Card size="sm" className="mb-0">
        <CardHeader>
          <CardTitle>{t("logs.detail.batch.title")}</CardTitle>
        </CardHeader>
        <CardContent>
          <DescriptionList>
            {batchId && (
              <DescriptionItem label={t("logs.detail.batch.batchId")}>
                <TruncatedValue value={batchId} />
              </DescriptionItem>
            )}
            {counts && (
              <>
                <DescriptionItem label={t("logs.detail.batch.successful")}>
                  {formatNumberWithCommas(counts.successful)}
                </DescriptionItem>
                <DescriptionItem label={t("logs.detail.batch.failed")}>
                  {counts.failed > 0 ? (
                    <Badge variant="secondary" className="bg-destructive/15 text-destructive">
                      {formatNumberWithCommas(counts.failed)}
                    </Badge>
                  ) : (
                    formatNumberWithCommas(counts.failed)
                  )}
                </DescriptionItem>
              </>
            )}
            {batchModels && (
              <DescriptionItem label={t("logs.detail.batch.models")}>{batchModels.join(", ")}</DescriptionItem>
            )}
          </DescriptionList>
        </CardContent>
      </Card>
    </div>
  );
}

function MetricsSection({
  logEntry,
  metadata,
  totalDurationMs,
}: {
  logEntry: LogEntry;
  metadata: Record<string, any>;
  totalDurationMs?: number | null;
}) {
  const { t } = useTranslation();
  const zone = useRequestLogTimeZone();
  const formatTimestamp = (value: string) => moment(value).toISOString(zone === "local");
  const completionStartTime = logEntry.completionStartTime;
  const ttftMs =
    completionStartTime && completionStartTime !== logEntry.endTime
      ? new Date(completionStartTime).getTime() - new Date(logEntry.startTime).getTime()
      : null;

  const responseCacheValue = String(logEntry.cache_hit ?? "").toLowerCase();
  const responseCacheKey = logEntry.cache_key && logEntry.cache_key !== "Cache OFF" ? logEntry.cache_key : undefined;
  const isResponseCacheHit = responseCacheValue === "true";
  const showResponseCache = isResponseCacheHit || responseCacheValue === "false" || responseCacheKey != null;
  const promptCacheReadTokens = Number(metadata?.additional_usage_values?.cache_read_input_tokens) || 0;
  const promptCacheCreationTokens = Number(metadata?.additional_usage_values?.cache_creation_input_tokens) || 0;

  const uncachedInputTokens = getUncachedInputTextTokens(metadata);
  const showAnthropicMessagesInputOutput =
    logEntry.call_type === "anthropic_messages" && uncachedInputTokens !== undefined;
  const reasoningTokens = getReasoningTokens(metadata);

  return (
    <div className="bg-card rounded-lg shadow-sm w-full max-w-full overflow-hidden mb-6">
      <Card size="sm" className="mb-0">
        <CardHeader>
          <CardTitle>{t("logs.detail.metrics.title")}</CardTitle>
        </CardHeader>
        <CardContent>
          <DescriptionList>
            {showAnthropicMessagesInputOutput ? (
              <>
                <DescriptionItem label={t("logs.detail.metrics.inputTokens")}>
                  {formatNumberWithCommas(uncachedInputTokens)}
                </DescriptionItem>
                <DescriptionItem label={t("logs.detail.metrics.outputTokens")}>
                  {formatNumberWithCommas(logEntry.completion_tokens)}
                </DescriptionItem>
              </>
            ) : (
              <DescriptionItem label={t("logs.detail.metrics.tokens")}>
                <TokenFlow
                  prompt={logEntry.prompt_tokens}
                  completion={logEntry.completion_tokens}
                  total={logEntry.total_tokens}
                />
              </DescriptionItem>
            )}
            {reasoningTokens !== undefined && reasoningTokens > 0 && (
              <DescriptionItem label={t("logs.detail.metrics.reasoningTokens")}>
                {formatNumberWithCommas(reasoningTokens)}
              </DescriptionItem>
            )}
            <DescriptionItem label={t("logs.detail.metrics.cost")}>
              ${formatNumberWithCommas(logEntry.spend || 0, 8)}
            </DescriptionItem>
            <DescriptionItem label={t("logs.detail.metrics.duration")}>
              {totalDurationMs != null ? (
                <span className="inline-flex items-baseline gap-1.5 tabular-nums">
                  <span className="font-semibold text-foreground">{formatRoutingDuration(totalDurationMs)}</span>
                  <span className="text-muted-foreground">{t("logs.detail.metrics.totalSuffix")}</span>
                </span>
              ) : (
                <>
                  {logEntry.request_duration_ms != null ? (logEntry.request_duration_ms / 1000).toFixed(3) : "-"}
                  {t("logs.detail.metrics.secondsSuffix")}
                </>
              )}
            </DescriptionItem>
            {ttftMs != null && ttftMs > 0 && (
              <DescriptionItem label={t("logs.detail.metrics.timeToFirstToken")}>
                {(ttftMs / 1000).toFixed(3)}
                {t("logs.detail.metrics.secondsSuffix")}
              </DescriptionItem>
            )}

            {showResponseCache && (
              <DescriptionItem
                label={
                  <MetricLabel
                    label={t("logs.detail.metrics.responseCache")}
                    tooltip={t(RESPONSE_CACHE_TOOLTIP)}
                    docsUrl={RESPONSE_CACHE_DOCS_URL}
                  />
                }
              >
                <Badge variant="secondary" className={isResponseCacheHit ? "bg-success/15 text-success" : undefined}>
                  {isResponseCacheHit ? t("logs.detail.metrics.hit") : t("logs.detail.metrics.miss")}
                </Badge>
              </DescriptionItem>
            )}
            {responseCacheKey && (
              <DescriptionItem
                label={
                  <MetricLabel
                    label={t("logs.detail.metrics.cacheKey")}
                    tooltip={t(CACHE_KEY_TOOLTIP)}
                    docsUrl={RESPONSE_CACHE_DOCS_URL}
                  />
                }
              >
                <TruncatedValue value={responseCacheKey} />
              </DescriptionItem>
            )}
            {promptCacheReadTokens > 0 && (
              <DescriptionItem
                label={
                  <MetricLabel
                    label={t("logs.detail.metrics.promptCacheReadTokens")}
                    tooltip={t(PROMPT_CACHE_READ_TOOLTIP)}
                    docsUrl={PROMPT_CACHE_DOCS_URL}
                  />
                }
              >
                {formatNumberWithCommas(promptCacheReadTokens)}
              </DescriptionItem>
            )}
            {promptCacheCreationTokens > 0 && (
              <DescriptionItem
                label={
                  <MetricLabel
                    label={t("logs.detail.metrics.promptCacheCreationTokens")}
                    tooltip={t(PROMPT_CACHE_CREATION_TOOLTIP)}
                    docsUrl={PROMPT_CACHE_DOCS_URL}
                  />
                }
              >
                {formatNumberWithCommas(promptCacheCreationTokens)}
              </DescriptionItem>
            )}

            {metadata?.litellm_overhead_time_ms !== undefined && metadata.litellm_overhead_time_ms !== null && (
              <DescriptionItem label={t("logs.detail.metrics.overhead")}>
                {t("logs.detail.metrics.overheadValue", { value: metadata.litellm_overhead_time_ms.toFixed(2) })}
              </DescriptionItem>
            )}

            <DescriptionItem label={t("logs.detail.metrics.retries")}>
              {metadata?.attempted_retries != null && metadata.attempted_retries > 0 && (
                <>
                  {metadata.attempted_retries}
                  {metadata.max_retries !== undefined && metadata.max_retries !== null
                    ? ` / ${metadata.max_retries}`
                    : ""}
                </>
              )}
              {metadata?.attempted_retries != null && metadata.attempted_retries <= 0 && (
                <Badge variant="secondary" className="bg-success/15 text-success">
                  {t("logs.detail.metrics.noRetries")}
                </Badge>
              )}
              {metadata?.attempted_retries == null && "-"}
            </DescriptionItem>

            <DescriptionItem label={t("logs.detail.metrics.startTime")}>
              {formatTimestamp(logEntry.startTime)}
            </DescriptionItem>
            <DescriptionItem label={t("logs.detail.metrics.endTime")}>
              {formatTimestamp(logEntry.endTime)}
            </DescriptionItem>
          </DescriptionList>
        </CardContent>
      </Card>
    </div>
  );
}

interface RequestResponseSectionProps {
  hasResponse: boolean;
  hasError: boolean;
  getRawRequest: () => any;
  getFormattedResponse: () => any;
  logEntry: LogEntry;
}

function RequestResponseSection({
  hasResponse,
  hasError,
  getRawRequest,
  getFormattedResponse,
  logEntry,
}: RequestResponseSectionProps) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(true);
  const [activeTab, setActiveTab] = useState<"request" | "response">("request");
  const [viewMode, setViewMode] = useState<"pretty" | "json">("pretty");

  const getCopyText = () => {
    const data = activeTab === "request" ? getRawRequest() : getFormattedResponse();
    return JSON.stringify(data, null, 2);
  };

  const totalSpend = logEntry.spend ?? 0;
  const promptTokens = logEntry.prompt_tokens || 0;
  const completionTokens = logEntry.completion_tokens || 0;
  const totalTokens = promptTokens + completionTokens;
  const costBreakdown = logEntry.metadata?.cost_breakdown;
  const useCostBreakdown = costBreakdown?.input_cost !== undefined && costBreakdown?.output_cost !== undefined;
  const estimatedInputCost = totalTokens > 0 ? (totalSpend * promptTokens) / totalTokens : 0;
  const estimatedOutputCost = totalTokens > 0 ? (totalSpend * completionTokens) / totalTokens : 0;
  const inputCost = useCostBreakdown ? costBreakdown!.input_cost ?? 0 : estimatedInputCost;
  const outputCost = useCostBreakdown ? costBreakdown!.output_cost ?? 0 : estimatedOutputCost;

  return (
    <div className="bg-card rounded-lg shadow-sm w-full max-w-full overflow-hidden mb-6">
      <Collapsible open={open} onOpenChange={setOpen}>
        <Tabs value={viewMode} onValueChange={(value) => setViewMode(value as "pretty" | "json")}>
          <div className="flex w-full items-center justify-between">
            <CollapsibleTrigger className="flex flex-1 items-center gap-3 px-4 py-3 text-left">
              {open ? (
                <ChevronDown className="size-3.5 shrink-0 text-muted-foreground" />
              ) : (
                <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" />
              )}
              <h3 className="m-0 text-lg font-medium text-foreground">{t("logs.detail.requestResponse.title")}</h3>
            </CollapsibleTrigger>
            <TabsList className="mr-4">
              <TabsTrigger value="pretty">{t("logs.detail.requestResponse.pretty")}</TabsTrigger>
              <TabsTrigger value="json">JSON</TabsTrigger>
            </TabsList>
          </div>
          <CollapsibleContent>
            <div>
              <TabsContent value="pretty">
                <PrettyMessagesView
                  request={getRawRequest()}
                  response={getFormattedResponse()}
                  metrics={{
                    prompt_tokens: promptTokens,
                    completion_tokens: completionTokens,
                    input_cost: inputCost,
                    output_cost: outputCost,
                  }}
                />
              </TabsContent>
              <TabsContent value="json">
                <Tabs value={activeTab} onValueChange={(key) => setActiveTab(key as typeof activeTab)}>
                  <div className="flex items-center justify-between">
                    <TabsList>
                      <TabsTrigger value="request">{t("logs.detail.requestResponse.request")}</TabsTrigger>
                      <TabsTrigger value="response">{t("logs.detail.requestResponse.response")}</TabsTrigger>
                    </TabsList>
                    <CopyButton
                      getText={getCopyText}
                      label={t("logs.detail.requestResponse.copyJson")}
                      disabled={activeTab === "response" && !hasResponse && !hasError}
                    />
                  </div>
                  <TabsContent value="request">
                    <div className="py-4">
                      <JsonViewer data={getRawRequest()} mode="formatted" />
                    </div>
                  </TabsContent>
                  <TabsContent value="response">
                    <div className="py-4">
                      {hasResponse || hasError ? (
                        <JsonViewer data={getFormattedResponse()} mode="formatted" />
                      ) : (
                        <div className="p-5 text-center text-muted-foreground italic">
                          {t("logs.detail.requestResponse.responseUnavailable")}
                        </div>
                      )}
                    </div>
                  </TabsContent>
                </Tabs>
              </TabsContent>
            </div>
          </CollapsibleContent>
        </Tabs>
      </Collapsible>
    </div>
  );
}

const GUARDRAIL_JUMP_LINK_GLYPH = {
  passed: "\u2713",
  flagged: "\u26A0",
  failed: "\u2717",
  not_run: "\u2013",
} as const;

const isPassedStatus = (status: unknown) => status === "pass" || status === "passed" || status === "success";
const isFlaggedStatus = (status: unknown) => status === "flagged" || status === "guardrail_flagged";
const isNotRunStatus = (status: unknown) => status === "not_run";

const guardrailJumpLinkOutcome = (evaluated: unknown[]): keyof typeof GUARDRAIL_JUMP_LINK_GLYPH => {
  if (evaluated.length === 0) return "not_run";
  if (evaluated.every(isPassedStatus)) return "passed";
  if (evaluated.every((s) => isPassedStatus(s) || isFlaggedStatus(s))) return "flagged";
  return "failed";
};

export function GuardrailJumpLink({ guardrailEntries }: { guardrailEntries: any[] }) {
  const { t } = useTranslation();
  const statuses = guardrailEntries.map((e) => e?.guardrail_status || e?.status);
  const evaluated = statuses.filter((s) => !isNotRunStatus(s));
  const notRunCount = statuses.length - evaluated.length;
  const outcome = guardrailJumpLinkOutcome(evaluated);

  const handleClick = () => {
    const el = document.getElementById("guardrail-section");
    if (el) el.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <div className="mb-3 text-left">
      <div
        onClick={handleClick}
        className={`inline-flex cursor-pointer items-center gap-1.5 rounded-[16px] border px-3 py-1 text-[13px] font-medium ${
          {
            passed: "border-success/20 bg-success/10 text-success",
            flagged: "border-warning/20 bg-warning/10 text-warning",
            failed: "border-destructive/20 bg-destructive/10 text-destructive",
            not_run: "border-border bg-muted text-muted-foreground",
          }[outcome]
        }`}
      >
        {GUARDRAIL_JUMP_LINK_GLYPH[outcome]} {t("logs.detail.guardrailJumpLink.evaluated", { count: evaluated.length })}
        {notRunCount > 0 ? t("logs.detail.guardrailJumpLink.notRun", { count: notRunCount }) : ""}
        <span className="text-[11px] opacity-70">{"\u2193"}</span>
      </div>
    </div>
  );
}

function MetadataSection({ metadata }: { metadata: Record<string, any> }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(true);

  return (
    <div className="bg-card rounded-lg shadow-sm w-full max-w-full overflow-hidden mb-6">
      <Collapsible open={open} onOpenChange={setOpen}>
        <CollapsibleTrigger className="flex w-full items-center gap-3 px-4 py-3 text-left">
          {open ? (
            <ChevronDown className="size-3.5 shrink-0 text-muted-foreground" />
          ) : (
            <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" />
          )}
          <h3 className="text-lg font-medium text-foreground">{t("logs.detail.metadata.title")}</h3>
        </CollapsibleTrigger>
        <CollapsibleContent>
          <div>
            <div className="mb-2 flex justify-end">
              <CopyButton getText={() => JSON.stringify(metadata, null, 2)} label={t("logs.detail.metadata.copy")} />
            </div>
            <pre className="m-0 max-h-[300px] overflow-y-auto text-[12px] break-all whitespace-pre-wrap [font-family:monospace]">
              {JSON.stringify(metadata, null, 2)}
            </pre>
          </div>
        </CollapsibleContent>
      </Collapsible>
    </div>
  );
}
