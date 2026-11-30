import type { DailyData, KeyMetricWithMetadata, SpendMetrics } from "@/components/UsagePage/types";
import { providerForModel } from "../overview/modelProvider";
import type { SeriesDay } from "../overview/overviewData";

export type PromptCachingDimension = "model_groups" | "models";

export interface ModelCacheKeyRow {
  apiKey: string;
  keyAlias: string;
  teamId: string | null;
  promptTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  uncachedTokens: number;
  hitRate: number;
}

export interface ModelDailyHitRate {
  date: string;
  hitRate: number;
  promptTokens: number;
  cacheReadTokens: number;
}

export interface ModelPromptCachingRow {
  model: string;
  provider: string;
  providerLabel: string;
  promptTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  uncachedTokens: number;
  hitRate: number;
  deltaPct: number | null;
  requests: number;
  spend: number;
  realizedSavings: number;
  gatewayInjectedSavings: number;
  estMissedSavings: number | null;
  firstSeenDate: string;
  activeDays: number;
  isNew: boolean;
  isLow: boolean;
  isRegression: boolean;
  isFlagged: boolean;
  diagnosis: string;
  recommendation: string;
  configSnippet: string;
  daily: readonly ModelDailyHitRate[];
  topKeys: readonly ModelCacheKeyRow[];
}

export interface PromptCachingSummary {
  overallHitRate: number;
  deltaPct: number | null;
  totalModels: number;
  flaggedCount: number;
  newFlaggedCount: number;
  regressionCount: number;
  totalPromptTokens: number;
  totalCacheReadTokens: number;
  totalCacheWriteTokens: number;
  totalUncachedTokens: number;
  totalRealizedSavings: number;
  totalEstMissedSavings: number;
}

export interface PromptCachingTrendPoint {
  date: string;
  label: string;
  [model: string]: string | number | null;
}

export interface PromptCachingAnalytics {
  summary: PromptCachingSummary;
  rows: readonly ModelPromptCachingRow[];
  flaggedRows: readonly ModelPromptCachingRow[];
  trendSeries: readonly PromptCachingTrendPoint[];
  trendModels: readonly string[];
  dailySparklines: readonly SeriesDay[];
  providers: readonly string[];
}

const PROVIDER_DISPLAY_NAMES: Readonly<Record<string, string>> = {
  anthropic: "Anthropic",
  openai: "OpenAI",
  gemini: "Google Gemini",
  vertex_ai: "Vertex AI",
  bedrock: "AWS Bedrock",
  azure: "Azure OpenAI",
  deepseek: "DeepSeek",
  mistral: "Mistral",
  cohere: "Cohere",
  xai: "xAI",
  meta_llama: "Meta Llama",
  dashscope: "Alibaba Qwen",
  moonshot: "Moonshot",
  perplexity: "Perplexity",
};

const REGRESSION_DROP_THRESHOLD_PP = 20;
const NEW_MODEL_MAX_ACTIVE_DAYS = 3;
const NEW_MODEL_MIN_RANGE_DAYS = 6;

const providerLabelFor = (provider: string): string =>
  PROVIDER_DISPLAY_NAMES[provider] ??
  provider
    .split(/[_-]/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");

const shortDateLabel = (iso: string): string => {
  const parsed = new Date(`${iso}T00:00:00`);
  if (Number.isNaN(parsed.getTime())) return iso;
  return parsed.toLocaleDateString("en-US", { month: "short", day: "numeric" });
};

interface ModelAccumulator {
  promptTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  requests: number;
  spend: number;
  realizedSavings: number;
  gatewayInjectedSavings: number;
  daily: Map<string, { promptTokens: number; cacheReadTokens: number }>;
  keys: Map<
    string,
    { alias: string; teamId: string | null; promptTokens: number; cacheReadTokens: number; cacheWriteTokens: number }
  >;
}

const emptyAccumulator = (): ModelAccumulator => ({
  promptTokens: 0,
  cacheReadTokens: 0,
  cacheWriteTokens: 0,
  requests: 0,
  spend: 0,
  realizedSavings: 0,
  gatewayInjectedSavings: 0,
  daily: new Map(),
  keys: new Map(),
});

const accumulateKeyBreakdown = (
  target: ModelAccumulator["keys"],
  breakdown: Readonly<Record<string, KeyMetricWithMetadata>> | undefined,
): void => {
  if (!breakdown) return;
  for (const [apiKey, entry] of Object.entries(breakdown)) {
    const existing = target.get(apiKey) ?? {
      alias: entry.metadata?.key_alias || `${apiKey.slice(0, 8)}...`,
      teamId: entry.metadata?.team_id ?? null,
      promptTokens: 0,
      cacheReadTokens: 0,
      cacheWriteTokens: 0,
    };
    existing.promptTokens += entry.metrics.prompt_tokens ?? 0;
    existing.cacheReadTokens += entry.metrics.cache_read_input_tokens ?? 0;
    existing.cacheWriteTokens += entry.metrics.cache_creation_input_tokens ?? 0;
    target.set(apiKey, existing);
  }
};

const addMetrics = (acc: ModelAccumulator, date: string, metrics: SpendMetrics): void => {
  const promptTokens = metrics.prompt_tokens ?? 0;
  const cacheReadTokens = metrics.cache_read_input_tokens ?? 0;
  const cacheWriteTokens = metrics.cache_creation_input_tokens ?? 0;

  acc.promptTokens += promptTokens;
  acc.cacheReadTokens += cacheReadTokens;
  acc.cacheWriteTokens += cacheWriteTokens;
  acc.requests += metrics.api_requests ?? 0;
  acc.spend += metrics.spend ?? 0;
  acc.realizedSavings += metrics.prompt_caching_savings_spend ?? 0;
  acc.gatewayInjectedSavings += metrics.gateway_injected_caching_savings_spend ?? 0;

  const dayBucket = acc.daily.get(date) ?? { promptTokens: 0, cacheReadTokens: 0 };
  dayBucket.promptTokens += promptTokens;
  dayBucket.cacheReadTokens += cacheReadTokens;
  acc.daily.set(date, dayBucket);
};

const computeSplitDelta = (daily: readonly ModelDailyHitRate[], sortedDates: readonly string[]): number | null => {
  if (daily.length < 2 || sortedDates.length < 4) return null;
  const splitIndex = Math.floor(sortedDates.length / 2);
  const cutoffDate = sortedDates[splitIndex];

  let earlyPrompt = 0;
  let earlyRead = 0;
  let recentPrompt = 0;
  let recentRead = 0;

  for (const point of daily) {
    if (point.date < cutoffDate) {
      earlyPrompt += point.promptTokens;
      earlyRead += point.cacheReadTokens;
    } else {
      recentPrompt += point.promptTokens;
      recentRead += point.cacheReadTokens;
    }
  }

  if (earlyPrompt <= 0 || recentPrompt <= 0) return null;
  const earlyRate = (earlyRead / earlyPrompt) * 100;
  const recentRate = (recentRead / recentPrompt) * 100;
  return Number((recentRate - earlyRate).toFixed(1));
};

const buildDiagnosis = (params: {
  model: string;
  provider: string;
  hitRate: number;
  cacheWriteTokens: number;
  isNew: boolean;
  isRegression: boolean;
  deltaPct: number | null;
  thresholdPct: number;
}): { diagnosis: string; recommendation: string; configSnippet: string } => {
  const { model, provider, hitRate, cacheWriteTokens, isNew, isRegression, deltaPct, thresholdPct } = params;
  const providerPrefix = model.includes("/") || provider === "unknown" ? model : `${provider}/${model}`;

  if (isNew && hitRate < thresholdPct) {
    return {
      diagnosis:
        cacheWriteTokens === 0
          ? "No cache write tokens recorded and gateway cache_control injection is off for this newly active model."
          : "New model is writing to cache without hitting reads yet, indicating changing prompt prefixes or short TTL.",
      recommendation: `Enable gateway cache_control_injection_points for ${model} or verify provider implicit caching eligibility (minimum prefix length).`,
      configSnippet: `model_list:\n  - model_name: ${model}\n    litellm_params:\n      model: ${providerPrefix}\n      cache_control_injection_points:\n        - location: message\n          role: system`,
    };
  }

  if (isRegression && deltaPct !== null) {
    return {
      diagnosis: `Cache hit rate dropped ${Math.abs(deltaPct).toFixed(1)} pp in the second half of this window, usually caused by a prompt prefix change moving dynamic context before static instructions or tool schemas.`,
      recommendation: `Check recent prompt template deployments on the top uncached keys for ${model} and keep static system/tool blocks at index 0.`,
      configSnippet: `# Keep static instructions and tool definitions first:\n# [system_prompt, tool_schemas, dynamic_context, user_message]\n# Model: ${model} (${deltaPct.toFixed(1)} pp vs earlier window)`,
    };
  }

  if (hitRate < thresholdPct) {
    return {
      diagnosis:
        cacheWriteTokens === 0
          ? "Low cache read share with zero cache writes. Callers may be injecting volatile values (timestamps, request IDs) early in the system prompt or sending prompts below the provider minimum."
          : "Cache writes are occurring but read reuse stays low, indicating prefix churn between turns.",
      recommendation: `Move dynamic metadata out of the system prefix or configure gateway cache_control_injection_points on ${model}.`,
      configSnippet: `model_list:\n  - model_name: ${model}\n    litellm_params:\n      model: ${providerPrefix}\n      cache_control_injection_points:\n        - location: message\n          role: system`,
    };
  }

  return {
    diagnosis: `Healthy prompt caching performance (${hitRate.toFixed(1)}% hit rate) across active requests.`,
    recommendation: "Keep existing prefix layout and cache control configuration active.",
    configSnippet: `# Healthy baseline on ${model}: ${hitRate.toFixed(1)}% cache hit rate`,
  };
};

interface ModelRowContext {
  sortedDates: readonly string[];
  latestDates: ReadonlySet<string>;
  thresholdPct: number;
  netSavingsPerCachedToken: number | null;
}

const buildModelRow = (model: string, acc: ModelAccumulator, ctx: ModelRowContext): ModelPromptCachingRow => {
  const { sortedDates, latestDates, thresholdPct, netSavingsPerCachedToken } = ctx;
  const provider = providerForModel(model) ?? "unknown";
  const uncachedTokens = Math.max(0, acc.promptTokens - acc.cacheReadTokens - acc.cacheWriteTokens);
  const hitRate = Number(((acc.cacheReadTokens / acc.promptTokens) * 100).toFixed(1));
  const daily: ModelDailyHitRate[] = [...acc.daily.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([date, bucket]) => ({
      date,
      promptTokens: bucket.promptTokens,
      cacheReadTokens: bucket.cacheReadTokens,
      hitRate: bucket.promptTokens > 0 ? Number(((bucket.cacheReadTokens / bucket.promptTokens) * 100).toFixed(1)) : 0,
    }));

  const firstSeenDate = daily[0]?.date ?? sortedDates[0] ?? "";
  const activeDays = daily.length;
  const isNew =
    sortedDates.length >= NEW_MODEL_MIN_RANGE_DAYS &&
    activeDays <= NEW_MODEL_MAX_ACTIVE_DAYS &&
    daily.every((d) => latestDates.has(d.date));
  const deltaPct = isNew ? null : computeSplitDelta(daily, sortedDates);
  const isRegression = deltaPct !== null && deltaPct <= -REGRESSION_DROP_THRESHOLD_PP;
  const isLow = hitRate < thresholdPct;
  const isFlagged = isLow || isRegression;
  const estMissedSavings =
    netSavingsPerCachedToken !== null ? Number((uncachedTokens * netSavingsPerCachedToken).toFixed(2)) : null;

  const topKeys: ModelCacheKeyRow[] = [...acc.keys.entries()]
    .map(([apiKey, k]) => {
      const keyUncached = Math.max(0, k.promptTokens - k.cacheReadTokens - k.cacheWriteTokens);
      return {
        apiKey,
        keyAlias: k.alias,
        teamId: k.teamId,
        promptTokens: k.promptTokens,
        cacheReadTokens: k.cacheReadTokens,
        cacheWriteTokens: k.cacheWriteTokens,
        uncachedTokens: keyUncached,
        hitRate: k.promptTokens > 0 ? Number(((k.cacheReadTokens / k.promptTokens) * 100).toFixed(1)) : 0,
      };
    })
    .sort((a, b) => b.uncachedTokens - a.uncachedTokens)
    .slice(0, 5);

  const diagnosisInput = {
    model,
    provider,
    hitRate,
    cacheWriteTokens: acc.cacheWriteTokens,
    isNew,
    isRegression,
    deltaPct,
    thresholdPct,
  };
  const guidance = buildDiagnosis(diagnosisInput);

  return {
    model,
    provider,
    providerLabel: providerLabelFor(provider),
    promptTokens: acc.promptTokens,
    cacheReadTokens: acc.cacheReadTokens,
    cacheWriteTokens: acc.cacheWriteTokens,
    uncachedTokens,
    hitRate,
    deltaPct,
    requests: acc.requests,
    spend: acc.spend,
    realizedSavings: acc.realizedSavings,
    gatewayInjectedSavings: acc.gatewayInjectedSavings,
    estMissedSavings,
    firstSeenDate,
    activeDays,
    isNew,
    isLow,
    isRegression,
    isFlagged,
    ...guidance,
    daily,
    topKeys,
  };
};

export function computePromptCachingAnalytics(
  results: readonly DailyData[],
  dimension: PromptCachingDimension = "model_groups",
  thresholdPct = 20,
): PromptCachingAnalytics {
  const sortedDays = [...results].sort((a, b) => a.date.localeCompare(b.date));
  const sortedDates = sortedDays.map((day) => day.date);
  const byModel = new Map<string, ModelAccumulator>();

  for (const day of sortedDays) {
    const entries = day.breakdown?.[dimension] ?? {};
    for (const [modelName, entry] of Object.entries(entries)) {
      if (!modelName) continue;
      const acc = byModel.get(modelName) ?? emptyAccumulator();
      addMetrics(acc, day.date, entry.metrics);
      accumulateKeyBreakdown(acc.keys, entry.api_key_breakdown);
      byModel.set(modelName, acc);
    }
  }

  let totalCachedTokens = 0;
  let totalRealizedSavings = 0;
  for (const acc of byModel.values()) {
    totalCachedTokens += acc.cacheReadTokens + acc.cacheWriteTokens;
    totalRealizedSavings += acc.realizedSavings;
  }
  const netSavingsPerCachedToken =
    totalCachedTokens > 0 && totalRealizedSavings > 0 ? totalRealizedSavings / totalCachedTokens : null;

  const latestDates = new Set(sortedDates.slice(-NEW_MODEL_MAX_ACTIVE_DAYS));

  const rowContext: ModelRowContext = {
    sortedDates,
    latestDates,
    thresholdPct,
    netSavingsPerCachedToken,
  };
  const rows: ModelPromptCachingRow[] = [];
  for (const [model, acc] of byModel.entries()) {
    if (acc.promptTokens <= 0) continue;
    const row = buildModelRow(model, acc, rowContext);
    rows.push(row);
  }

  rows.sort((a, b) => a.hitRate - b.hitRate);
  const flaggedRows = rows.filter((r) => r.isFlagged);

  const totalPromptTokens = rows.reduce((sum, r) => sum + r.promptTokens, 0);
  const totalCacheReadTokens = rows.reduce((sum, r) => sum + r.cacheReadTokens, 0);
  const totalCacheWriteTokens = rows.reduce((sum, r) => sum + r.cacheWriteTokens, 0);
  const totalUncachedTokens = rows.reduce((sum, r) => sum + r.uncachedTokens, 0);
  const totalEstMissedSavings = rows.reduce((sum, r) => sum + (r.estMissedSavings ?? 0), 0);
  const overallHitRate =
    totalPromptTokens > 0 ? Number(((totalCacheReadTokens / totalPromptTokens) * 100).toFixed(1)) : 0;

  const overallDaily: ModelDailyHitRate[] = sortedDays.map((day) => {
    const p = day.metrics.prompt_tokens ?? 0;
    const cr = day.metrics.cache_read_input_tokens ?? 0;
    return {
      date: day.date,
      promptTokens: p,
      cacheReadTokens: cr,
      hitRate: p > 0 ? Number(((cr / p) * 100).toFixed(1)) : 0,
    };
  });
  const overallDeltaPct = computeSplitDelta(overallDaily, sortedDates);

  const trendFlagged = flaggedRows.slice(0, 3).map((r) => r.model);
  const trendHealthy = [...rows]
    .filter((r) => !r.isFlagged)
    .sort((a, b) => b.promptTokens - a.promptTokens)
    .slice(0, 2)
    .map((r) => r.model);
  const trendModels = [...trendHealthy, ...trendFlagged];

  const rowMap = new Map(rows.map((r) => [r.model, r]));
  const trendSeries: PromptCachingTrendPoint[] = sortedDates.map((date) => {
    const point: PromptCachingTrendPoint = { date, label: shortDateLabel(date) };
    for (const modelName of trendModels) {
      const modelRow = rowMap.get(modelName);
      const dayEntry = modelRow?.daily.find((d) => d.date === date);
      point[modelName] = dayEntry ? dayEntry.hitRate : null;
    }
    return point;
  });

  const dailySparklines: SeriesDay[] = sortedDays.map((day) => {
    const p = day.metrics.prompt_tokens ?? 0;
    const cr = day.metrics.cache_read_input_tokens ?? 0;
    const cw = day.metrics.cache_creation_input_tokens ?? 0;
    const uncached = Math.max(0, p - cr - cw);
    const dayBreakdown = day.breakdown?.[dimension] ?? {};
    let lowModels = 0;
    for (const entry of Object.values(dayBreakdown)) {
      const mp = entry.metrics.prompt_tokens ?? 0;
      const mcr = entry.metrics.cache_read_input_tokens ?? 0;
      if (mp > 0 && (mcr / mp) * 100 < thresholdPct) {
        lowModels += 1;
      }
    }
    return {
      date: day.date,
      label: shortDateLabel(day.date),
      hitRate: p > 0 ? Number(((cr / p) * 100).toFixed(1)) : 0,
      flaggedModels: lowModels,
      uncachedTokens: uncached,
      realizedSavings: Number((day.metrics.prompt_caching_savings_spend ?? 0).toFixed(2)),
    };
  });

  const providers = [...new Set(rows.map((r) => r.provider))];

  return {
    summary: {
      overallHitRate,
      deltaPct: overallDeltaPct,
      totalModels: rows.length,
      flaggedCount: flaggedRows.length,
      newFlaggedCount: flaggedRows.filter((r) => r.isNew).length,
      regressionCount: flaggedRows.filter((r) => r.isRegression).length,
      totalPromptTokens,
      totalCacheReadTokens,
      totalCacheWriteTokens,
      totalUncachedTokens,
      totalRealizedSavings,
      totalEstMissedSavings,
    },
    rows,
    flaggedRows,
    trendSeries,
    trendModels,
    dailySparklines,
    providers,
  };
}
