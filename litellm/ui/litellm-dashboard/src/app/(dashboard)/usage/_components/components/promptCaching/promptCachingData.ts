import type { DailyData, KeyMetricWithMetadata, SpendMetrics } from "@/components/UsagePage/types";
import { providerForModel } from "../overview/modelProvider";
import { cacheHitRatio, positiveCacheSavingsRate, uncachedPromptTokens } from "@/components/UsagePage/cacheMetrics";
import { colorForModel, formatDayLabel, modelColorMap, type Series, type SeriesDay } from "../overview/overviewData";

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
  cacheWriteTokens: number;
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

export interface PromptCachingAnalytics {
  summary: PromptCachingSummary;
  rows: readonly ModelPromptCachingRow[];
  flaggedRows: readonly ModelPromptCachingRow[];
  trend: Series;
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
const MIN_EST_MISSED_SAVINGS_USD = 1;
const NEW_MODEL_MAX_ACTIVE_DAYS = 3;
const NEW_MODEL_MIN_RANGE_DAYS = 6;

const providerLabelFor = (provider: string): string =>
  PROVIDER_DISPLAY_NAMES[provider] ??
  provider
    .split(/[_-]/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");

const hitRatePct = (promptTokens: number, cacheReadTokens: number): number =>
  Number((cacheHitRatio(promptTokens, cacheReadTokens) * 100).toFixed(1));

interface ModelAccumulator {
  promptTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  requests: number;
  spend: number;
  realizedSavings: number;
  gatewayInjectedSavings: number;
  daily: Map<string, Pick<ModelDailyHitRate, "promptTokens" | "cacheReadTokens" | "cacheWriteTokens">>;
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

  const dayBucket = acc.daily.get(date) ?? { promptTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0 };
  dayBucket.promptTokens += promptTokens;
  dayBucket.cacheReadTokens += cacheReadTokens;
  dayBucket.cacheWriteTokens += cacheWriteTokens;
  acc.daily.set(date, dayBucket);
};

const computeSplitTrend = (
  daily: readonly ModelDailyHitRate[],
  sortedDates: readonly string[],
): { deltaPct: number; recentCoverage: number } | null => {
  if (daily.length < 2 || sortedDates.length < 4) return null;
  const splitIndex = Math.floor(sortedDates.length / 2);
  const cutoffDate = sortedDates[splitIndex];

  let earlyPrompt = 0;
  let earlyRead = 0;
  let recentPrompt = 0;
  let recentRead = 0;
  let recentWritten = 0;

  for (const point of daily) {
    if (point.date < cutoffDate) {
      earlyPrompt += point.promptTokens;
      earlyRead += point.cacheReadTokens;
    } else {
      recentPrompt += point.promptTokens;
      recentRead += point.cacheReadTokens;
      recentWritten += point.cacheWriteTokens;
    }
  }

  if (earlyPrompt <= 0 || recentPrompt <= 0) return null;
  const earlyRate = cacheHitRatio(earlyPrompt, earlyRead) * 100;
  const recentRate = cacheHitRatio(recentPrompt, recentRead) * 100;
  return {
    deltaPct: Number((recentRate - earlyRate).toFixed(1)),
    recentCoverage: hitRatePct(recentPrompt, recentRead + recentWritten),
  };
};

const estimateMissedSavings = (uncachedTokens: number, netSavingsPerCachedToken: number | null): number | null =>
  netSavingsPerCachedToken === null ? null : Number((uncachedTokens * netSavingsPerCachedToken).toFixed(2));

const isMaterial = (estMissedSavings: number | null): boolean =>
  estMissedSavings === null || estMissedSavings >= MIN_EST_MISSED_SAVINGS_USD;

interface ModelRowContext {
  sortedDates: readonly string[];
  latestDates: ReadonlySet<string>;
  thresholdPct: number;
  netSavingsPerCachedToken: number | null;
}

const buildModelRow = (model: string, acc: ModelAccumulator, ctx: ModelRowContext): ModelPromptCachingRow => {
  const { sortedDates, latestDates, thresholdPct, netSavingsPerCachedToken } = ctx;
  const provider = providerForModel(model) ?? "unknown";
  const uncachedTokens = uncachedPromptTokens(acc.promptTokens, acc.cacheReadTokens, acc.cacheWriteTokens);
  const hitRate = hitRatePct(acc.promptTokens, acc.cacheReadTokens);
  const daily: ModelDailyHitRate[] = [...acc.daily.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([date, bucket]) => ({
      date,
      ...bucket,
      hitRate: hitRatePct(bucket.promptTokens, bucket.cacheReadTokens),
    }));

  const firstSeenDate = daily[0]?.date ?? sortedDates[0] ?? "";
  const activeDays = daily.length;
  const isNew =
    sortedDates.length >= NEW_MODEL_MIN_RANGE_DAYS &&
    activeDays <= NEW_MODEL_MAX_ACTIVE_DAYS &&
    daily.every((d) => latestDates.has(d.date));
  const trend = isNew ? null : computeSplitTrend(daily, sortedDates);
  const deltaPct = trend?.deltaPct ?? null;
  const estMissedSavings = estimateMissedSavings(uncachedTokens, netSavingsPerCachedToken);
  const material = isMaterial(estMissedSavings);
  const dropped = trend !== null && trend.deltaPct <= -REGRESSION_DROP_THRESHOLD_PP;
  const isRegression = material && dropped && trend.recentCoverage < thresholdPct;
  const coveragePct = hitRatePct(acc.promptTokens, acc.cacheReadTokens + acc.cacheWriteTokens);
  const isLow = material && coveragePct < thresholdPct;
  const isFlagged = isLow || isRegression;

  const topKeys: ModelCacheKeyRow[] = [...acc.keys.entries()]
    .map(([apiKey, k]) => {
      const keyUncached = uncachedPromptTokens(k.promptTokens, k.cacheReadTokens, k.cacheWriteTokens);
      return {
        apiKey,
        keyAlias: k.alias,
        teamId: k.teamId,
        promptTokens: k.promptTokens,
        cacheReadTokens: k.cacheReadTokens,
        cacheWriteTokens: k.cacheWriteTokens,
        uncachedTokens: keyUncached,
        hitRate: hitRatePct(k.promptTokens, k.cacheReadTokens),
      };
    })
    .sort((a, b) => b.uncachedTokens - a.uncachedTokens)
    .slice(0, 5);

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
  const netSavingsPerCachedToken = positiveCacheSavingsRate(totalCachedTokens, totalRealizedSavings);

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
  const overallHitRate = hitRatePct(totalPromptTokens, totalCacheReadTokens);

  const overallDaily: ModelDailyHitRate[] = sortedDays.map((day) => {
    const p = day.metrics.prompt_tokens ?? 0;
    const cr = day.metrics.cache_read_input_tokens ?? 0;
    return {
      date: day.date,
      promptTokens: p,
      cacheReadTokens: cr,
      cacheWriteTokens: day.metrics.cache_creation_input_tokens ?? 0,
      hitRate: hitRatePct(p, cr),
    };
  });
  const overallDeltaPct = computeSplitTrend(overallDaily, sortedDates)?.deltaPct ?? null;

  const trendFlagged = flaggedRows.slice(0, 3).map((r) => r.model);
  const trendHealthy = [...rows]
    .filter((r) => !r.isFlagged)
    .sort((a, b) => b.promptTokens - a.promptTokens)
    .slice(0, 2)
    .map((r) => r.model);
  const trendLabels = [...trendHealthy, ...trendFlagged];
  const trendKeys = trendLabels.map((_, index) => `s${index}`);
  const modelColors = modelColorMap(results);

  const rowMap = new Map(rows.map((r) => [r.model, r]));
  const trend: Series = {
    keys: trendKeys,
    labels: trendLabels,
    colors: trendLabels.map((model) => colorForModel(model, modelColors)),
    data: sortedDates.map((date) => ({
      date,
      label: formatDayLabel(date),
      ...Object.fromEntries(
        trendLabels.map((model, index) => [
          trendKeys[index],
          rowMap.get(model)?.daily.find((day) => day.date === date)?.hitRate ?? null,
        ]),
      ),
    })),
  };

  const dailySparklines: SeriesDay[] = sortedDays.map((day) => {
    const p = day.metrics.prompt_tokens ?? 0;
    const cr = day.metrics.cache_read_input_tokens ?? 0;
    const cw = day.metrics.cache_creation_input_tokens ?? 0;
    const uncached = uncachedPromptTokens(p, cr, cw);
    const dayBreakdown = day.breakdown?.[dimension] ?? {};
    let lowModels = 0;
    for (const entry of Object.values(dayBreakdown)) {
      const mp = entry.metrics.prompt_tokens ?? 0;
      const mcr = entry.metrics.cache_read_input_tokens ?? 0;
      const mcw = entry.metrics.cache_creation_input_tokens ?? 0;
      const missedSavings = estimateMissedSavings(uncachedPromptTokens(mp, mcr, mcw), netSavingsPerCachedToken);
      if (mp > 0 && isMaterial(missedSavings) && hitRatePct(mp, mcr + mcw) < thresholdPct) {
        lowModels += 1;
      }
    }
    return {
      date: day.date,
      label: formatDayLabel(day.date),
      hitRate: hitRatePct(p, cr),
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
    trend,
    dailySparklines,
    providers,
  };
}
