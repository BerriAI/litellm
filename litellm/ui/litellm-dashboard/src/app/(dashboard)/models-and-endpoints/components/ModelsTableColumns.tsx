"use client";

import { ColumnDef } from "@tanstack/react-table";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import { CredentialIdentity } from "@/components/shared/CredentialIdentity";
import { Copy, Info, Loader2, Pencil, RefreshCw, Trash2 } from "lucide-react";

import { ProviderLogo } from "@/components/molecules/models/ProviderLogo";
import { ModelData } from "@/components/model_dashboard/types";
import { DataTableSortHeader } from "@/components/shared/DataTable";
import { CellTooltip, DateCell, formatCellDate, IdCell, StatusBadge } from "@/components/shared/table_cells";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card";
import { Switch } from "@/components/ui/switch";
import { getDisplayModelName } from "@/components/view_model/model_name_display";
import { copyToClipboard, formatPerSecondCost } from "@/utils/dataUtils";
import i18n from "@/i18n/i18n";
import { canViewModelApiBase } from "@/utils/roles";

export const MODEL_ID_COLUMN_ID = "model_info_id";
export const MODEL_NAME_COLUMN_ID = "model_name";
export const CREDENTIALS_COLUMN_ID = "litellm_credential_name";
export const CREATED_BY_COLUMN_ID = "model_info_created_by";
export const UPDATED_AT_COLUMN_ID = "model_info_updated_at";
export const COSTS_COLUMN_ID = "input_cost";
export const TEAM_ID_COLUMN_ID = "model_info_team_id";
export const ACCESS_GROUPS_COLUMN_ID = "model_info_access_groups";
export const STATUS_COLUMN_ID = "model_info_db_model";

export const MODEL_TABLE_SORT_COLUMN_IDS = [
  MODEL_NAME_COLUMN_ID,
  CREATED_BY_COLUMN_ID,
  UPDATED_AT_COLUMN_ID,
  COSTS_COLUMN_ID,
  STATUS_COLUMN_ID,
] as const;

export type ModelTableSortColumnId = (typeof MODEL_TABLE_SORT_COLUMN_IDS)[number];

export const isModelTableSortColumnId = (columnId: string): columnId is ModelTableSortColumnId =>
  (MODEL_TABLE_SORT_COLUMN_IDS as readonly string[]).includes(columnId);

const COLUMN_ID_TO_SERVER_SORT_FIELD: Record<string, string> = {
  [COSTS_COLUMN_ID]: "costs",
  [STATUS_COLUMN_ID]: "status",
  [CREATED_BY_COLUMN_ID]: "created_at",
  [UPDATED_AT_COLUMN_ID]: "updated_at",
};

export const toServerSortField = (columnId: string): string => COLUMN_ID_TO_SERVER_SORT_FIELD[columnId] ?? columnId;

const formatShortDate = (value: string | null | undefined): string | null => {
  if (!value) {
    return null;
  }
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? null : formatCellDate(date, "date");
};

function ModelInformationCell({
  model,
  displayName,
  deploymentCount,
}: {
  model: ModelData;
  displayName: string;
  deploymentCount?: number;
}) {
  const { t } = useTranslation();
  const litellmModelName = model.litellm_model_name || "-";

  return (
    <HoverCard>
      <HoverCardTrigger
        render={
          <div className="flex min-w-0 items-center gap-2.5" data-testid={`model-information-${model.model_info.id}`} />
        }
      >
        {model.provider ? (
          <ProviderLogo provider={model.provider} logoUrl={model.model_info.logo_url} className="size-6 shrink-0" />
        ) : (
          <span className="flex size-6 shrink-0 items-center justify-center rounded-md bg-muted text-xs text-muted-foreground">
            -
          </span>
        )}
        <span className="flex min-w-0 flex-col gap-0.5">
          <span className="flex min-w-0 items-center gap-1.5">
            <span className="max-w-60 truncate text-sm font-medium text-foreground" title={displayName}>
              {displayName}
            </span>
            {deploymentCount !== undefined && (
              <Badge variant="outline" className="shrink-0 font-normal text-muted-foreground">
                {t("modelsAndEndpoints.modelsTableColumns.information.deploymentCount", { count: deploymentCount })}
              </Badge>
            )}
          </span>
          <span className="max-w-60 truncate font-mono text-xs text-muted-foreground" title={litellmModelName}>
            {litellmModelName}
          </span>
        </span>
      </HoverCardTrigger>
      <HoverCardContent align="start" className="w-80">
        <div className="flex flex-col gap-3">
          <div className="flex items-center gap-2">
            {model.provider ? (
              <ProviderLogo provider={model.provider} logoUrl={model.model_info.logo_url} className="size-4 shrink-0" />
            ) : null}
            <span className="truncate text-xs text-muted-foreground">
              {model.provider || t("modelsAndEndpoints.modelsTableColumns.unknownProvider")}
            </span>
          </div>
          <div className="flex flex-col gap-0.5">
            <span className="text-xs text-muted-foreground">
              {t("modelsAndEndpoints.modelsTableColumns.information.publicModelName")}
            </span>
            <span className="truncate text-sm font-medium text-foreground" title={displayName}>
              {displayName}
            </span>
          </div>
          <div className="flex flex-col gap-0.5">
            <span className="text-xs text-muted-foreground">
              {t("modelsAndEndpoints.modelsTableColumns.information.litellmModelName")}
            </span>
            <span className="flex min-w-0 items-center gap-1.5">
              <span className="truncate font-mono text-sm text-foreground" title={litellmModelName}>
                {litellmModelName}
              </span>
              <button
                type="button"
                aria-label={t("modelsAndEndpoints.modelsTableColumns.information.copyLitellmModelName")}
                data-testid={`copy-litellm-model-name-${model.model_info.id}`}
                className="shrink-0 cursor-pointer text-muted-foreground hover:text-foreground"
                onClick={() =>
                  void copyToClipboard(
                    litellmModelName,
                    t("modelsAndEndpoints.modelsTableColumns.information.litellmModelNameCopied"),
                  )
                }
              >
                <Copy className="size-3.5" />
              </button>
            </span>
          </div>
        </div>
      </HoverCardContent>
    </HoverCard>
  );
}

function CredentialsHeader() {
  const { t } = useTranslation();
  return (
    <span className="flex items-center gap-1">
      {t("modelsAndEndpoints.modelsTableColumns.columns.credentials")}
      <HoverCard>
        <HoverCardTrigger
          render={
            <button
              type="button"
              aria-label={t("modelsAndEndpoints.modelsTableColumns.credentialTypes.aboutAriaLabel")}
              data-testid="credentials-header-info"
              className="cursor-pointer text-muted-foreground hover:text-foreground"
            />
          }
        >
          <Info className="size-3.5" />
        </HoverCardTrigger>
        <HoverCardContent align="start" className="w-80">
          <div className="flex flex-col gap-3">
            <span className="text-sm font-medium text-foreground">
              {t("modelsAndEndpoints.modelsTableColumns.credentialTypes.title")}
            </span>
            <div className="flex flex-col gap-1">
              <span className="flex items-center gap-1.5 text-sm font-medium text-info">
                <RefreshCw className="size-3.5" />
                {t("modelsAndEndpoints.modelsTableColumns.credentialTypes.reusable")}
              </span>
              <span className="text-xs text-muted-foreground">
                {t("modelsAndEndpoints.modelsTableColumns.credentialTypes.reusableDescription")}
              </span>
            </div>
            <div className="flex flex-col gap-1">
              <span className="flex items-center gap-1.5 text-sm font-medium text-foreground">
                <Pencil className="size-3.5" />
                {t("modelsAndEndpoints.modelsTableColumns.credentialTypes.manual")}
              </span>
              <span className="text-xs text-muted-foreground">
                {t("modelsAndEndpoints.modelsTableColumns.credentialTypes.manualDescription")}
              </span>
            </div>
          </div>
        </HoverCardContent>
      </HoverCard>
    </span>
  );
}

function CredentialsCell({ credentialName, label }: { credentialName: string | undefined; label: string | undefined }) {
  const { t } = useTranslation();
  if (!credentialName) {
    return (
      <Badge variant="outline" className="gap-1 font-normal text-muted-foreground">
        <Pencil className="size-3" />
        {t("modelsAndEndpoints.modelsTableColumns.credentialTypes.manual")}
      </Badge>
    );
  }

  return (
    <CredentialIdentity
      credentialName={credentialName}
      label={label}
      icon={<RefreshCw className="size-3 shrink-0" />}
      className="text-xs font-medium text-info"
    />
  );
}

function CreatedByCell({ model }: { model: ModelData }) {
  const { t } = useTranslation();
  const isConfigModel = !model.model_info?.db_model;
  const createdAt = formatShortDate(model.model_info.created_at);
  const primary = isConfigModel
    ? t("modelsAndEndpoints.modelsTableColumns.createdBy.definedInConfig")
    : model.model_info.created_by || t("modelsAndEndpoints.modelsTableColumns.createdBy.unknown");
  const secondaryForDbModel = createdAt ?? t("modelsAndEndpoints.modelsTableColumns.createdBy.unknownDate");

  return (
    <div className="flex min-w-0 flex-col gap-0.5">
      <span className="max-w-44 truncate text-sm text-foreground" title={primary}>
        {primary}
      </span>
      <span className="truncate text-xs text-muted-foreground">{isConfigModel ? "-" : secondaryForDbModel}</span>
    </div>
  );
}

function CostRow({ label, value }: { label: string; value: string }) {
  return (
    <span className="flex items-baseline gap-1.5">
      <span className="text-[10px] font-semibold tracking-wider text-muted-foreground">{label}</span>
      <span className="text-xs font-medium tabular-nums text-foreground">{value}</span>
    </span>
  );
}

function CostsCell({ model }: { model: ModelData }) {
  const { t } = useTranslation();
  const { input_cost: inputCost, output_cost: outputCost, output_cost_per_second: perSecond } = model;
  const hasPerSecond = perSecond != null;
  const showInput = inputCost != null && (!hasPerSecond || Number(inputCost) > 0);
  const showOutput = outputCost != null && (!hasPerSecond || Number(outputCost) > 0);

  if (!showInput && !showOutput && !hasPerSecond) {
    return <span className="text-sm text-muted-foreground">-</span>;
  }

  return (
    <CellTooltip
      content={
        hasPerSecond
          ? t("modelsAndEndpoints.modelsTableColumns.costs.perSecondTooltip")
          : t("modelsAndEndpoints.modelsTableColumns.costs.tooltip")
      }
      trigger={
        <div className="flex flex-col gap-0.5 whitespace-nowrap">
          {showInput && (
            <CostRow label={t("modelsAndEndpoints.modelsTableColumns.costs.input")} value={`$${inputCost}`} />
          )}
          {showOutput && (
            <CostRow label={t("modelsAndEndpoints.modelsTableColumns.costs.output")} value={`$${outputCost}`} />
          )}
          {hasPerSecond && (
            <CostRow
              label={t("modelsAndEndpoints.modelsTableColumns.costs.output")}
              value={formatPerSecondCost(perSecond)}
            />
          )}
        </div>
      }
    />
  );
}

function AccessGroupsCell({ accessGroups }: { accessGroups: string[] | null }) {
  const { t } = useTranslation();
  if (!accessGroups || accessGroups.length === 0) {
    return <span className="text-sm text-muted-foreground">-</span>;
  }

  const [first, ...overflow] = accessGroups;

  return (
    <div className="flex min-w-0 items-center gap-1">
      <Badge variant="outline" className="max-w-36 truncate border-info/20 bg-info/10 font-normal text-info">
        {first}
      </Badge>
      {overflow.length > 0 && (
        <CellTooltip
          content={
            <div className="flex max-w-[280px] flex-col gap-0.5">
              {overflow.map((group) => (
                <span key={group}>{group}</span>
              ))}
            </div>
          }
          trigger={
            <Badge variant="outline" className="shrink-0 cursor-default font-normal">
              {t("modelsAndEndpoints.modelsTableColumns.accessGroups.more", { hiddenCount: overflow.length })}
            </Badge>
          }
        />
      )}
    </div>
  );
}

interface ModelRowActionsProps {
  model: ModelData;
  userRole: string;
  userID: string;
  isViewOnly: boolean;
  isPausing: boolean;
  onDeleteClick?: (modelId: string) => void;
  onTogglePauseClick?: (modelId: string, blocked: boolean) => void | Promise<void>;
}

function ModelRowActions({
  model,
  userRole,
  userID,
  isViewOnly,
  isPausing,
  onDeleteClick,
  onTogglePauseClick,
}: ModelRowActionsProps) {
  const { t } = useTranslation();
  const modelId = model.model_info?.id;
  const isConfigModel = !model.model_info?.db_model;
  const isAdmin = userRole === "Admin" && !isViewOnly;
  const canEditModel = !isViewOnly && (isAdmin || model.model_info?.created_by === userID);
  const isBlocked = model.model_info?.blocked === true;
  const isPauseToggleable = !isConfigModel && isAdmin && Boolean(onTogglePauseClick);

  const resolvePauseTooltip = (): string => {
    if (isConfigModel) {
      return t("modelsAndEndpoints.modelsTableColumns.actions.configPauseTooltip");
    }
    if (!isAdmin) {
      return t("modelsAndEndpoints.modelsTableColumns.actions.adminOnlyPauseTooltip");
    }
    return isBlocked
      ? t("modelsAndEndpoints.modelsTableColumns.actions.resumeTooltip")
      : t("modelsAndEndpoints.modelsTableColumns.actions.pauseTooltip");
  };

  const deleteTooltip = isConfigModel
    ? t("modelsAndEndpoints.modelsTableColumns.actions.configDeleteTooltip")
    : t("modelsAndEndpoints.modelsTableColumns.actions.delete");

  return (
    <div className="flex items-center justify-end gap-1.5">
      <span className="flex w-8 shrink-0 items-center justify-center">
        {isPausing ? (
          <Loader2
            className="size-4 animate-spin text-muted-foreground"
            data-testid={`model-pause-pending-${modelId}`}
          />
        ) : (
          <CellTooltip
            content={resolvePauseTooltip()}
            trigger={
              <span className="inline-flex">
                <Switch
                  size="sm"
                  checked={!isBlocked}
                  disabled={!isPauseToggleable}
                  aria-label={
                    isBlocked
                      ? t("modelsAndEndpoints.modelsTableColumns.actions.resume")
                      : t("modelsAndEndpoints.modelsTableColumns.actions.pause")
                  }
                  data-testid={`model-pause-toggle-${modelId}`}
                  onCheckedChange={(nextChecked) => {
                    if (isPauseToggleable && onTogglePauseClick && modelId) {
                      void onTogglePauseClick(modelId, !nextChecked);
                    }
                  }}
                />
              </span>
            }
          />
        )}
      </span>
      <CellTooltip
        content={deleteTooltip}
        trigger={
          <span className="inline-flex">
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label={t("modelsAndEndpoints.modelsTableColumns.actions.delete")}
              data-testid={`model-delete-${modelId}`}
              disabled={isConfigModel || !canEditModel}
              className="text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
              onClick={() => {
                if (onDeleteClick && modelId) {
                  onDeleteClick(modelId);
                }
              }}
            >
              <Trash2 className="size-4" />
            </Button>
          </span>
        }
      />
    </div>
  );
}

export interface ModelsTableColumnDeps {
  userRole: string;
  userID: string;
  isViewOnly: boolean;
  onModelIdClick: (modelId: string) => void;
  onTeamIdClick: (teamId: string) => void;
  onDeleteClick?: (modelId: string) => void;
  onTogglePauseClick?: (modelId: string, blocked: boolean) => void | Promise<void>;
  pausingModelId?: string | null;
  credentialLabels?: ReadonlyMap<string, string>;
  deploymentCounts?: ReadonlyMap<string, number>;
}

export const getModelsTableColumns = (
  {
    userRole,
    userID,
    isViewOnly,
    onModelIdClick,
    onTeamIdClick,
    onDeleteClick,
    onTogglePauseClick,
    pausingModelId,
    credentialLabels,
    deploymentCounts,
  }: ModelsTableColumnDeps,
  t: TFunction = i18n.t.bind(i18n),
): ColumnDef<ModelData>[] => [
  {
    id: MODEL_ID_COLUMN_ID,
    accessorFn: (row) => row.model_info.id,
    meta: { title: t("modelsAndEndpoints.modelsTableColumns.columns.modelId") },
    header: t("modelsAndEndpoints.modelsTableColumns.columns.modelId"),
    enableSorting: false,
    size: 140,
    minSize: 90,
    cell: ({ row }) => (
      <IdCell
        value={row.original.model_info.id}
        onClick={onModelIdClick}
        dataTestId={`model-id-${row.original.model_info.id}`}
      />
    ),
  },
  {
    id: MODEL_NAME_COLUMN_ID,
    accessorFn: (row) => row.model_name ?? "",
    meta: { title: t("modelsAndEndpoints.modelsTableColumns.columns.modelInformation"), skeleton: "twoLine" },
    header: ({ column }) => (
      <DataTableSortHeader
        column={column}
        title={t("modelsAndEndpoints.modelsTableColumns.columns.modelInformation")}
      />
    ),
    enableSorting: true,
    size: 280,
    minSize: 160,
    cell: ({ row }) => (
      <ModelInformationCell
        model={row.original}
        displayName={getDisplayModelName(row.original) || "-"}
        deploymentCount={deploymentCounts?.get(row.original.model_name)}
      />
    ),
  },
  ...(canViewModelApiBase(userRole, isViewOnly)
    ? [
        {
          id: "api_base",
          accessorFn: (row) => row.api_base,
          meta: { title: t("modelsAndEndpoints.modelsTableColumns.columns.apiBase") },
          header: t("modelsAndEndpoints.modelsTableColumns.columns.apiBase"),
          enableSorting: false,
          size: 245,
          minSize: 130,
          cell: ({ row }) => (
            <span className="block truncate text-xs text-muted-foreground" title={row.original.api_base}>
              {row.original.api_base || "-"}
            </span>
          ),
        } satisfies ColumnDef<ModelData>,
      ]
    : []),
  {
    id: CREDENTIALS_COLUMN_ID,
    accessorFn: (row) => row.litellm_params?.litellm_credential_name ?? "",
    meta: { title: t("modelsAndEndpoints.modelsTableColumns.columns.credentials") },
    header: () => <CredentialsHeader />,
    enableSorting: false,
    size: 180,
    minSize: 110,
    cell: ({ row }) => {
      const credentialName = row.original.litellm_params?.litellm_credential_name;
      return (
        <CredentialsCell
          credentialName={credentialName}
          label={credentialName ? credentialLabels?.get(credentialName) : undefined}
        />
      );
    },
  },
  {
    id: CREATED_BY_COLUMN_ID,
    accessorFn: (row) => row.model_info.created_by ?? "",
    meta: { title: t("modelsAndEndpoints.modelsTableColumns.columns.createdBy"), skeleton: "twoLine" },
    header: ({ column }) => (
      <DataTableSortHeader column={column} title={t("modelsAndEndpoints.modelsTableColumns.columns.createdBy")} />
    ),
    enableSorting: true,
    size: 180,
    minSize: 110,
    cell: ({ row }) => <CreatedByCell model={row.original} />,
  },
  {
    id: UPDATED_AT_COLUMN_ID,
    accessorFn: (row) => row.model_info.updated_at ?? "",
    meta: { title: t("modelsAndEndpoints.modelsTableColumns.columns.updatedAt") },
    header: ({ column }) => (
      <DataTableSortHeader column={column} title={t("modelsAndEndpoints.modelsTableColumns.columns.updatedAt")} />
    ),
    enableSorting: true,
    size: 140,
    minSize: 100,
    cell: ({ row }) => <DateCell value={row.original.model_info.updated_at} precision="date" />,
  },
  {
    id: COSTS_COLUMN_ID,
    accessorFn: (row) => row.input_cost,
    meta: { title: t("modelsAndEndpoints.modelsTableColumns.columns.costs"), numeric: true },
    header: ({ column }) => (
      <DataTableSortHeader column={column} title={t("modelsAndEndpoints.modelsTableColumns.columns.costs")} />
    ),
    enableSorting: true,
    size: 130,
    minSize: 90,
    cell: ({ row }) => <CostsCell model={row.original} />,
  },
  {
    id: TEAM_ID_COLUMN_ID,
    accessorFn: (row) => row.model_info.team_id ?? "",
    meta: { title: t("modelsAndEndpoints.modelsTableColumns.columns.teamId") },
    header: t("modelsAndEndpoints.modelsTableColumns.columns.teamId"),
    enableSorting: false,
    size: 140,
    minSize: 90,
    cell: ({ row }) => (
      <IdCell
        value={row.original.model_info.team_id}
        onClick={onTeamIdClick}
        dataTestId={`model-team-id-${row.original.model_info.id}`}
      />
    ),
  },
  {
    id: ACCESS_GROUPS_COLUMN_ID,
    accessorFn: (row) => row.model_info.access_groups ?? [],
    meta: { title: t("modelsAndEndpoints.modelsTableColumns.columns.modelAccessGroup"), skeleton: "chips" },
    header: t("modelsAndEndpoints.modelsTableColumns.columns.modelAccessGroup"),
    enableSorting: false,
    size: 200,
    minSize: 120,
    cell: ({ row }) => <AccessGroupsCell accessGroups={row.original.model_info.access_groups} />,
  },
  {
    id: STATUS_COLUMN_ID,
    accessorFn: (row) => row.model_info.db_model,
    meta: { title: t("modelsAndEndpoints.modelsTableColumns.columns.source"), skeleton: "badge" },
    header: ({ column }) => (
      <DataTableSortHeader column={column} title={t("modelsAndEndpoints.modelsTableColumns.columns.source")} />
    ),
    enableSorting: true,
    size: 140,
    minSize: 100,
    cell: ({ row }) =>
      row.original.model_info.db_model ? (
        <StatusBadge tone="info" label={t("modelsAndEndpoints.modelsTableColumns.source.dbModel")} />
      ) : (
        <StatusBadge tone="neutral" label={t("modelsAndEndpoints.modelsTableColumns.source.configModel")} />
      ),
  },
  {
    id: "actions",
    meta: {
      title: t("modelsAndEndpoints.modelsTableColumns.columns.actions"),
      className: "text-right",
      headerClassName: "text-right",
    },
    header: t("modelsAndEndpoints.modelsTableColumns.columns.actions"),
    enableSorting: false,
    enableHiding: false,
    enableResizing: false,
    size: 110,
    minSize: 110,
    cell: ({ row }) => (
      <ModelRowActions
        model={row.original}
        userRole={userRole}
        userID={userID}
        isViewOnly={isViewOnly}
        isPausing={pausingModelId === row.original.model_info?.id}
        onDeleteClick={onDeleteClick}
        onTogglePauseClick={onTogglePauseClick}
      />
    ),
  },
];
