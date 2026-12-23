export const cacheHitRatio = (promptTokens: number, cacheReadTokens: number): number =>
  promptTokens > 0 ? cacheReadTokens / promptTokens : 0;

export const uncachedPromptTokens = (promptTokens: number, cacheReadTokens: number, cacheWriteTokens: number): number =>
  Math.max(0, promptTokens - cacheReadTokens - cacheWriteTokens);

export const netCacheSavingsRate = (cacheReadAndWriteTokens: number, realizedSavings: number): number | null =>
  cacheReadAndWriteTokens > 0 ? realizedSavings / cacheReadAndWriteTokens : null;

export const positiveCacheSavingsRate = (cacheReadAndWriteTokens: number, realizedSavings: number): number | null => {
  const rate = netCacheSavingsRate(cacheReadAndWriteTokens, realizedSavings);
  if (rate === null || rate <= 0) return null;
  return rate;
};

export interface CacheMetricInput {
  prompt_tokens: number;
  completion_tokens?: number;
  cache_read_input_tokens?: number | null;
  cache_creation_input_tokens?: number | null;
}

export interface DailyCacheMetricEntry {
  date: string;
  metrics: CacheMetricInput;
}

export interface DailyCacheHitRatePoint extends Record<string, unknown> {
  date: string;
  cache_hit_rate: number | null;
  cache_read_input_tokens: number;
  cache_creation_input_tokens: number;
  prompt_tokens: number;
}

export const PROMPT_CACHE_HIT_RATE_FORMULA = "Cache read tokens / total input tokens × 100 (excludes output tokens)";

const nonNegativeTokens = (value: number | null | undefined): number =>
  typeof value === "number" && Number.isFinite(value) && value > 0 ? value : 0;

export const calculateCacheHitRate = (cacheReadInputTokens: number, promptTokens: number): number | null => {
  const inputTokens = nonNegativeTokens(promptTokens);
  if (inputTokens === 0) return null;
  return (100 * nonNegativeTokens(cacheReadInputTokens)) / inputTokens;
};

export const aggregateCacheHitRate = (entries: readonly CacheMetricInput[]): number | null => {
  const totals = entries.reduce(
    (acc, entry) => ({
      cacheRead: acc.cacheRead + nonNegativeTokens(entry.cache_read_input_tokens),
      promptTokens: acc.promptTokens + nonNegativeTokens(entry.prompt_tokens),
    }),
    { cacheRead: 0, promptTokens: 0 },
  );
  return calculateCacheHitRate(totals.cacheRead, totals.promptTokens);
};

export const buildDailyCacheHitRateSeries = (dailyData: readonly DailyCacheMetricEntry[]): DailyCacheHitRatePoint[] => {
  const buckets = dailyData.reduce<
    Record<string, { cache_read_input_tokens: number; cache_creation_input_tokens: number; prompt_tokens: number }>
  >((acc, entry) => {
    const existing = acc[entry.date] ?? {
      cache_read_input_tokens: 0,
      cache_creation_input_tokens: 0,
      prompt_tokens: 0,
    };
    return {
      ...acc,
      [entry.date]: {
        cache_read_input_tokens:
          existing.cache_read_input_tokens + nonNegativeTokens(entry.metrics.cache_read_input_tokens),
        cache_creation_input_tokens:
          existing.cache_creation_input_tokens + nonNegativeTokens(entry.metrics.cache_creation_input_tokens),
        prompt_tokens: existing.prompt_tokens + nonNegativeTokens(entry.metrics.prompt_tokens),
      },
    };
  }, {});

  return Object.entries(buckets)
    .sort(([dateA], [dateB]) => dateA.localeCompare(dateB))
    .map(([date, totals]) => ({
      date,
      cache_hit_rate: calculateCacheHitRate(totals.cache_read_input_tokens, totals.prompt_tokens),
      cache_read_input_tokens: totals.cache_read_input_tokens,
      cache_creation_input_tokens: totals.cache_creation_input_tokens,
      prompt_tokens: totals.prompt_tokens,
    }));
};

export const formatCacheHitRate = (rate: number | null | undefined, noDataLabel = "No data"): string => {
  if (typeof rate !== "number" || !Number.isFinite(rate)) return noDataLabel;
  return `${rate.toFixed(1)}%`;
};

export const formatCacheHitRateTick = (value: number): string => {
  if (!Number.isFinite(value)) return "";
  return Number.isInteger(value) ? `${value}%` : `${value.toFixed(1)}%`;
};
