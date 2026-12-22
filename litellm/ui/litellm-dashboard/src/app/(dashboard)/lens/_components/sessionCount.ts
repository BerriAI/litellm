import type { TFunction } from "i18next";

export const sessionCount = (count: number, t: TFunction): string =>
  t("lensSpendInsights.work.sessionCount", { count, total: t("format.number", { val: count }) });
