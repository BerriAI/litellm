import { useTranslation } from "react-i18next";

import { formatUtcDay } from "./utcDay";

export default function PeriodLabel({ start, end }: { start: string; end: string }) {
  const { t } = useTranslation();
  return (
    <p className="text-sm text-muted-foreground">
      {t("vscodeCopilot.period", { start: formatUtcDay(t, start), end: formatUtcDay(t, end) })}
    </p>
  );
}
