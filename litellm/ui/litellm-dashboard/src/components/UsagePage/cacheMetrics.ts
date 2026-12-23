export const cacheHitRatio = (promptTokens: number, cacheReadTokens: number): number =>
  promptTokens > 0 ? cacheReadTokens / promptTokens : 0;

export const uncachedPromptTokens = (promptTokens: number, cacheReadTokens: number, cacheWriteTokens: number): number =>
  Math.max(0, promptTokens - cacheReadTokens - cacheWriteTokens);

export const uncachedPromptRatio = (promptTokens: number, cacheReadTokens: number, cacheWriteTokens: number): number =>
  promptTokens > 0 ? uncachedPromptTokens(promptTokens, cacheReadTokens, cacheWriteTokens) / promptTokens : 0;

export const netCacheSavingsRate = (cacheReadAndWriteTokens: number, realizedSavings: number): number | null =>
  cacheReadAndWriteTokens > 0 ? realizedSavings / cacheReadAndWriteTokens : null;

export const positiveCacheSavingsRate = (cacheReadAndWriteTokens: number, realizedSavings: number): number | null => {
  const rate = netCacheSavingsRate(cacheReadAndWriteTokens, realizedSavings);
  if (rate === null || rate <= 0) return null;
  return rate;
};
