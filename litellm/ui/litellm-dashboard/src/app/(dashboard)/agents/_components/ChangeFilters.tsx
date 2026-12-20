import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import type { ChangeSummary } from "./changeRequests";

export const states = ["proposed", "rejected", "withdrawn", "deployed"] as const;

type Props = {
  admin: boolean;
  status?: ChangeSummary["status"];
  onChange: (filter: { changeStatus: ChangeSummary["status"] | null }) => void;
  onRefresh: () => void;
};

export function ChangeFilters({ admin, status, onChange, onRefresh }: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return (
    <div className="flex flex-wrap items-end justify-between gap-2">
      <label className="grid gap-1">
        {t("status")}
        <select
          className="h-9 rounded-md border bg-background py-1 pr-8 pl-2 text-sm"
          value={status ?? ""}
          onChange={(e) => onChange({ changeStatus: states.find((item) => item === e.target.value) ?? null })}
        >
          {!admin && <option value="">{t("all")}</option>}
          {states.map((item) => (
            <option key={item} value={item}>
              {t(`state.${item}`)}
            </option>
          ))}
        </select>
      </label>
      <Button variant="outline" onClick={onRefresh}>
        {t("reload")}
      </Button>
    </div>
  );
}
