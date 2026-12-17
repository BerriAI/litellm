import { KeyRound } from "lucide-react";
import { useTranslation } from "react-i18next";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import type { HomeKey } from "./useHomeUsage";

const ALL_KEYS = "all";
const keyValue = (key: string) => `key:${key}`;

const buttonClass = "h-6 rounded bg-muted/65 px-2 text-xs aria-pressed:bg-primary aria-pressed:text-primary-foreground";

export default function HomeKeyFilter({
  keys,
  selected,
  loading,
  onChange,
}: {
  keys: readonly HomeKey[];
  selected: HomeKey | null;
  loading: boolean;
  onChange: (key: HomeKey | null) => void;
}) {
  const { t } = useTranslation();
  const options = selected && !keys.some(({ key }) => key === selected.key) ? [selected, ...keys] : keys;
  const filterLabel = t("home.consumption.keyFilter");

  return (
    <div className="min-w-0 rounded-lg border bg-card px-2.5 py-1.5">
      <div className="mb-0.5 flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
        <KeyRound aria-hidden="true" className="size-3.5" />
        {filterLabel}
      </div>
      <div className="overflow-x-auto">
        <ToggleGroup
          spacing={1}
          size="sm"
          aria-label={filterLabel}
          aria-busy={loading}
          value={[selected ? keyValue(selected.key) : ALL_KEYS]}
          onValueChange={([value]) => onChange(options.find(({ key }) => keyValue(key) === value) ?? null)}
          className="p-0.5"
        >
          <ToggleGroupItem value={ALL_KEYS} className={buttonClass}>
            {t("home.consumption.allKeys")}
          </ToggleGroupItem>
          {options.map(({ key, label }) => (
            <ToggleGroupItem key={key} value={keyValue(key)} title={label} className={`${buttonClass} max-w-36`}>
              <span className="truncate">{label}</span>
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
      </div>
    </div>
  );
}
