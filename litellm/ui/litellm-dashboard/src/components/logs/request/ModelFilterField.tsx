"use client";

import { useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronUp } from "lucide-react";
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";

import { useInfiniteModelInfo } from "@/app/(dashboard)/hooks/models/useModels";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { apiClient } from "@/components/networking";
import { PaginatedSearchSelect } from "@/components/shared/PaginatedSearchSelect";
import { DataTableFilterField } from "@/components/shared/DataTable";
import type { SearchSelectOption } from "@/components/shared/SearchSelect";
import { Button } from "@/components/ui/button";

import { isResolvedModelSelection, type ResolvedModelSelection } from "./modelFilterSelection";
import type { LogsWindow } from "./useLogFilterLogic";

interface ModelOption extends SearchSelectOption {
  wildcard: boolean;
}

interface ModelCounts {
  models: { model: string; request_count: number }[];
  is_capped: boolean;
  log_limit: number;
}

interface ModelFilterFieldProps {
  value: unknown;
  onChange: (value: string | ResolvedModelSelection | undefined) => void;
  logsWindow: LogsWindow;
  teamId: string;
}

type ModelInfoPages = NonNullable<ReturnType<typeof useInfiniteModelInfo>["data"]>["pages"];

function modelOptions(pages: ModelInfoPages, t: TFunction): ModelOption[] {
  const byId = new Map<string, ModelOption>();
  for (const page of pages) {
    for (const model of page.data) {
      const modelId = model.model_info?.id;
      if (!modelId || byId.has(modelId)) continue;
      const label = model.model_name || modelId;
      const wildcard = label.includes("*");
      const option = {
        label,
        value: modelId,
        wildcard,
        sublabel: wildcard
          ? t("logs.request.filters.expandWildcard")
          : t("logs.request.filters.modelIdSublabel", { modelId }),
      };
      byId.set(modelId, option);
    }
  }
  return [...byId.values()];
}

interface ResolvedModelOptionsProps {
  deploymentId: string;
  deploymentName: string;
  selected?: string;
  onChange: ModelFilterFieldProps["onChange"];
  logsWindow: LogsWindow;
  teamId: string;
}

function ResolvedModelOptions({
  deploymentId,
  deploymentName,
  selected,
  onChange,
  logsWindow,
  teamId,
}: ResolvedModelOptionsProps) {
  const { t } = useTranslation();
  const { accessToken, userId, userRole } = useAuthorized();
  const query = {
    ...logsWindow,
    model_id: deploymentId,
    team_id: teamId || undefined,
    count_resolved_models: true,
  };
  const countQuery = {
    queryKey: ["logs", "resolved-models", userId, userRole, query],
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      apiClient.get<ModelCounts>("/spend/logs/ui", { accessToken, signal, query }),
    enabled: Boolean(accessToken),
    retry: false,
  } as const;
  const counts = useQuery(countQuery);
  const pickModel = (model: string) => onChange({ deploymentId, deploymentName, model });
  const cappedNotice = counts.data?.is_capped
    ? t("logs.request.filters.cappedResolvedModels", { limit: t("format.number", { val: counts.data.log_limit }) })
    : null;

  return (
    <div className="flex max-h-56 flex-col overflow-y-auto rounded-md border p-1">
      <Button
        type="button"
        variant="ghost"
        className="justify-start aria-pressed:bg-accent"
        aria-pressed={selected === undefined}
        onClick={() => onChange(deploymentId)}
      >
        {t("logs.request.filters.allResolvedModels")}
      </Button>
      {counts.data?.models.map(({ model, request_count }) => {
        const countLabel = t("logs.request.filters.resolvedModelRequests", {
          count: request_count,
          formattedCount: t("format.number", { val: request_count }),
        });
        return (
          <Button
            key={model}
            type="button"
            variant="ghost"
            className="justify-between aria-pressed:bg-accent"
            aria-label={`${model} ${countLabel}`}
            aria-pressed={selected === model}
            onClick={() => pickModel(model)}
          >
            <span className="truncate">{model}</span>
            <span className="text-xs text-muted-foreground">{countLabel}</span>
          </Button>
        );
      })}
      <span className="px-3 text-xs text-muted-foreground" role="status">
        {counts.isPending && t("logs.request.filters.loadingResolvedModels")}
        {counts.isError && t("logs.request.filters.failedResolvedModels")}
        {counts.data?.models.length === 0 && t("logs.request.filters.noResolvedModels")}
        {cappedNotice}
      </span>
    </div>
  );
}

export function ModelFilterField({ value, onChange, logsWindow, teamId }: ModelFilterFieldProps) {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const [picked, setPicked] = useState<ModelOption>();
  const [expanded, setExpanded] = useState(false);
  const { data, fetchNextPage, hasNextPage, isFetchingNextPage, isLoading } = useInfiniteModelInfo(
    50,
    search || undefined,
  );
  const resolved = isResolvedModelSelection(value) ? value : undefined;
  const deploymentId = resolved?.deploymentId ?? (typeof value === "string" ? value : "");

  const options = useMemo(() => modelOptions(data?.pages ?? [], t), [data, t]);

  const deployment =
    options.find((option) => option.value === deploymentId) ?? (picked?.value === deploymentId ? picked : undefined);
  const wildcardName = resolved?.deploymentName ?? (deployment?.wildcard ? deployment.label : undefined);
  const showModels = expanded && wildcardName !== undefined;
  const pickDeployment = (next: string | null) => {
    const option = options.find((item) => item.value === next);
    setPicked(option);
    setExpanded(option?.wildcard ?? false);
    onChange(next ?? undefined);
  };

  return (
    <DataTableFilterField label={t("logs.request.filters.model")}>
      <PaginatedSearchSelect
        options={options}
        value={deploymentId}
        onValueChange={pickDeployment}
        onSearchChange={setSearch}
        onLoadMore={() => void fetchNextPage()}
        hasNextPage={hasNextPage}
        isLoading={isLoading}
        isFetchingNextPage={isFetchingNextPage}
        placeholder={t("logs.request.filters.modelPlaceholder")}
        emptyText={t("logs.request.filters.noModels")}
      />
      {wildcardName !== undefined && (
        <Button
          type="button"
          variant="ghost"
          className="justify-between"
          aria-expanded={showModels}
          onClick={() => setExpanded(!showModels)}
        >
          {t("logs.request.filters.resolvedModels")}
          {showModels ? <ChevronUp /> : <ChevronDown />}
        </Button>
      )}
      {showModels && (
        <ResolvedModelOptions
          deploymentId={deploymentId}
          deploymentName={wildcardName}
          selected={resolved?.model}
          onChange={onChange}
          logsWindow={logsWindow}
          teamId={teamId}
        />
      )}
    </DataTableFilterField>
  );
}
