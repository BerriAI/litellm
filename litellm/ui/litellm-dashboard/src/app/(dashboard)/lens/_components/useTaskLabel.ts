import { useTranslation } from "react-i18next";

const TASK_LABEL_KEYS = {
  feature: "lensSpendInsights.tasks.feature",
  debugging: "lensSpendInsights.tasks.debugging",
  incident: "lensSpendInsights.tasks.incident",
  code_review: "lensSpendInsights.tasks.code_review",
  testing: "lensSpendInsights.tasks.testing",
  refactor: "lensSpendInsights.tasks.refactor",
  infra: "lensSpendInsights.tasks.infra",
  research: "lensSpendInsights.tasks.research",
  data: "lensSpendInsights.tasks.data",
  docs: "lensSpendInsights.tasks.docs",
  unlabeled: "lensSpendInsights.tasks.unlabeled",
  other_tasks: "lensSpendInsights.tasks.other",
  other_series: "lensSpendInsights.tasks.other",
} as const;

const isKnownTask = (task: string): task is keyof typeof TASK_LABEL_KEYS => Object.hasOwn(TASK_LABEL_KEYS, task);

export const lowerFirst = (label: string): string => label.charAt(0).toLowerCase() + label.slice(1);

export const useTaskLabel = (): ((task: string) => string) => {
  const { t } = useTranslation();
  return (task) => (isKnownTask(task) ? t(TASK_LABEL_KEYS[task]) : task);
};
