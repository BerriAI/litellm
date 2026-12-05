import { CircleMinus, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";
import { v4 as uuidv4 } from "uuid";
import { useMCPServers } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import { SearchSelect } from "@/components/shared/SearchSelect";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { mcpRateLimitOptions, type McpRateLimitRow } from "./mcpRateLimits";

interface McpRateLimitEditorProps {
  id?: string;
  value?: McpRateLimitRow[];
  onChange: (rows: McpRateLimitRow[]) => void;
  onBlur?: () => void;
  teamId?: string | null;
  userId?: string | null;
}

export function McpRateLimitEditor({ id, value = [], onChange, onBlur, teamId, userId }: McpRateLimitEditorProps) {
  const { t } = useTranslation();
  const { data: servers = [], isLoading, isError, refetch } = useMCPServers(teamId, userId);
  const options = mcpRateLimitOptions(servers);
  const used = new Set(value.map(({ server }) => server));
  const showNoServers = !isLoading && !isError && options.length === 0;
  const update = (rowId: string, patch: Partial<McpRateLimitRow>) =>
    onChange(value.map((row) => (row.id === rowId ? { ...row, ...patch } : row)));

  return (
    <div className="space-y-2" onBlur={onBlur}>
      {value.map((row, index) => (
        <div key={row.id} className="flex flex-wrap items-center gap-2 sm:flex-nowrap">
          <div className="min-w-0 flex-1 basis-48">
            <SearchSelect
              inputId={index === 0 ? id : undefined}
              aria-label={t("mcpRateLimits.server", { number: index + 1 })}
              options={options.filter((option) => option.value === row.server || !used.has(option.value))}
              value={row.server}
              onValueChange={(server) => update(row.id, { server })}
              placeholder={t("mcpRateLimits.selectServer")}
              emptyText={isLoading ? t("mcpRateLimits.loading") : t("mcpRateLimits.noServers")}
            />
          </div>
          <Input
            aria-label={t("mcpRateLimits.rpm", { number: index + 1 })}
            type="number"
            min={0}
            max={Number.MAX_SAFE_INTEGER}
            step={1}
            className="w-32"
            value={row.rpm ?? ""}
            onChange={(event) => update(row.id, { rpm: event.target.value === "" ? null : Number(event.target.value) })}
            placeholder={t("mcpRateLimits.rpmPlaceholder")}
          />
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="text-destructive"
            aria-label={t("mcpRateLimits.remove", { number: index + 1 })}
            onClick={() => onChange(value.filter((other) => other.id !== row.id))}
          >
            <CircleMinus className="size-4" />
          </Button>
        </div>
      ))}
      {isError && (
        <p role="alert" className="text-sm text-destructive">
          {t("mcpRateLimits.loadFailed")}{" "}
          <Button type="button" variant="link" size="sm" onClick={() => void refetch()}>
            {t("mcpRateLimits.retry")}
          </Button>
        </p>
      )}
      <Button
        id={value.length === 0 ? id : undefined}
        aria-label={t("mcpRateLimits.add")}
        type="button"
        variant="outline"
        size="sm"
        disabled={isLoading || options.every((option) => used.has(option.value))}
        onClick={() => onChange([...value, { id: uuidv4(), server: null, rpm: null }])}
      >
        <Plus className="size-3" />
        {t("mcpRateLimits.add")}
      </Button>
      {showNoServers && <p className="text-xs text-muted-foreground">{t("mcpRateLimits.noServers")}</p>}
    </div>
  );
}
