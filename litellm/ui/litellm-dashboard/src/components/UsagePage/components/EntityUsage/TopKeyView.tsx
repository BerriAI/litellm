import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { BarChart } from "@/components/shared/charts";
import { DataTable } from "@/components/shared/DataTable";
import { IdCell, MoneyCell } from "@/components/shared/table_cells";
import { ChevronDownIcon, ChevronUpIcon } from "@heroicons/react/outline";
import { Segmented } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { SimpleTooltip } from "@/components/ui/tooltip";
import type { ParseKeys } from "i18next";
import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { formatNumberWithCommas } from "../../../../utils/dataUtils";
import { transformKeyInfo } from "../../../key_team_helpers/transform_key_info";
import { keyInfoV1Call } from "../../../networking";
import KeyInfoView from "../../../templates/key_info_view";
import { TagUsage } from "../../types";
import { storedKeyId } from "../../keyActivityData";
import { useResetDetailState } from "@/hooks/useUrlTab";
import type { ColumnDef } from "@tanstack/react-table";

const TOP_KEYS_LIMITS = [5, 10, 25, 50] as const;
const LIMIT_OPTIONS = TOP_KEYS_LIMITS.map((limit) => ({ value: String(limit), label: String(limit) }));

type ViewMode = "table" | "chart";
const VIEW_OPTIONS = [
  { value: "table", labelKey: "usage.topKeys.viewOptions.table" },
  { value: "chart", labelKey: "usage.topKeys.viewOptions.chart" },
] as const satisfies readonly { value: ViewMode; labelKey: ParseKeys }[];

const BAR_COLOR = "#2b3fd6";
const QUIET_HEADER = { headerClassName: "font-normal" };

export interface TopKeyItem {
  api_key: string;
  key_alias: string | null;
  user?: string | null;
  key_exists?: boolean | null;
  key_info_available?: boolean | null;
  tags?: TagUsage[] | null;
  spend: number;
}

const KEY_NOT_IN_DATABASE_TOOLTIP: ParseKeys = "usage.topKeys.keyNotInDatabase";

const canOpenKeyInfo = (item: TopKeyItem) => item.key_info_available ?? item.key_exists !== false;

interface TopKeyViewProps {
  topKeys: TopKeyItem[];
  teams: any[] | null;
  showTags?: boolean;
  topKeysLimit: number;
  setTopKeysLimit: (limit: number) => void;
  compact?: boolean;
}

const TopKeyView: React.FC<TopKeyViewProps> = ({
  topKeys,
  teams,
  showTags = false,
  topKeysLimit,
  setTopKeysLimit,
  compact = false,
}) => {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const resetDetailState = useResetDetailState();
  const [isModalOpen, setIsModalOpen] = useState<boolean>(false);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [keyData, setKeyData] = useState<any | undefined>(undefined);
  const [viewMode, setViewMode] = useState<ViewMode>("table");
  const [expandedTags, setExpandedTags] = useState<Set<string>>(new Set());

  const toggleTagsExpansion = (apiKey: string) => {
    setExpandedTags((prev) => {
      const newSet = new Set(prev);
      if (newSet.has(apiKey)) {
        newSet.delete(apiKey);
      } else {
        newSet.add(apiKey);
      }
      return newSet;
    });
  };

  const handleKeyClick = async (item: TopKeyItem) => {
    if (!accessToken || !canOpenKeyInfo(item)) return;

    try {
      const keyId = storedKeyId(item.api_key);
      const keyInfo = await keyInfoV1Call(accessToken, keyId);
      const transformedKeyData = transformKeyInfo(keyInfo);

      resetDetailState();
      setKeyData(transformedKeyData);
      setSelectedKey(keyId);
      setIsModalOpen(true); // Open modal when key is clicked
    } catch (error) {
      console.error("Error fetching key info:", error);
    }
  };

  const handleClose = React.useCallback(() => {
    resetDetailState();
    setIsModalOpen(false);
    setSelectedKey(null);
    setKeyData(undefined);
  }, [resetDetailState]);

  // Handle clicking outside the modal
  const handleOutsideClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.target === e.currentTarget) {
      handleClose();
    }
  };

  // Handle escape key
  React.useEffect(() => {
    const handleEscapeKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && isModalOpen) {
        handleClose();
      }
    };

    document.addEventListener("keydown", handleEscapeKey);
    return () => document.removeEventListener("keydown", handleEscapeKey);
  }, [isModalOpen, handleClose]);

  // Define columns for the table view
  const baseColumns = [
    {
      header: t("usage.topKeys.columns.keyId"),
      accessorKey: "api_key",
      meta: QUIET_HEADER,
      cell: (info: any) =>
        canOpenKeyInfo(info.row.original) ? (
          <IdCell value={info.getValue()} onClick={() => handleKeyClick(info.row.original)} />
        ) : (
          <IdCell value={info.getValue()} variant="plain" tooltip={t(KEY_NOT_IN_DATABASE_TOOLTIP)} />
        ),
    },
    {
      header: t("usage.topKeys.columns.keyAlias"),
      accessorKey: "key_alias",
      meta: QUIET_HEADER,
      cell: (info: any) => info.getValue() || "-",
    },
    ...(topKeys.some((k) => k.user)
      ? [
          {
            header: t("usage.topKeys.columns.user"),
            accessorKey: "user",
            meta: QUIET_HEADER,
            cell: (info: any) => info.getValue() || "-",
          },
        ]
      : []),
  ];

  const tagsColumn = {
    header: t("usage.topKeys.columns.tags"),
    accessorKey: "tags",
    meta: QUIET_HEADER,
    cell: (info: any) => {
      const tags = info.getValue() as TagUsage[] | undefined;
      const apiKey = info.row.original.api_key;
      const isExpanded = expandedTags.has(apiKey);

      if (!tags || tags.length === 0) {
        return "-";
      }

      const sortedTags = tags.sort((a, b) => b.usage - a.usage);
      const displayTags = isExpanded ? sortedTags : sortedTags.slice(0, 2);
      const hasMoreTags = tags.length > 2;

      return (
        <div className="overflow-hidden">
          <div className="flex flex-wrap items-center gap-1">
            {displayTags.map((tag, index) => (
              <SimpleTooltip
                key={index}
                content={
                  <div>
                    <div>
                      <span className="text-muted-foreground">{t("usage.topKeys.tagTooltip.name")}</span> {tag.tag}
                    </div>
                    <div>
                      <span className="text-muted-foreground">{t("usage.topKeys.tagTooltip.spend")}</span>{" "}
                      {tag.usage > 0 && tag.usage < 0.01 ? "<$0.01" : `$${formatNumberWithCommas(tag.usage, 2)}`}
                    </div>
                  </div>
                }
              >
                <span className="rounded-md bg-muted px-1.5 py-0.5 text-xs text-muted-foreground">
                  {tag.tag.slice(0, 7)}...
                </span>
              </SimpleTooltip>
            ))}
            {hasMoreTags && (
              <button
                onClick={() => toggleTagsExpansion(apiKey)}
                className="ml-0.5 rounded-md p-1 transition-colors hover:bg-accent"
                title={isExpanded ? t("usage.topKeys.showFewerTags") : t("usage.topKeys.showAllTags")}
              >
                {isExpanded ? (
                  <ChevronUpIcon className="h-3 w-3 text-muted-foreground" />
                ) : (
                  <ChevronDownIcon className="h-3 w-3 text-muted-foreground" />
                )}
              </button>
            )}
          </div>
        </div>
      );
    },
  };

  const spendColumn = {
    header: t("usage.topKeys.columns.spend"),
    accessorKey: "spend",
    meta: { ...QUIET_HEADER, numeric: true },
    cell: (info: any) => <MoneyCell value={info.getValue()} decimals={2} />,
  };

  const compactColumns: ColumnDef<TopKeyItem>[] = [
    {
      header: t("usage.topKeys.columns.keyAlias"),
      accessorKey: "key_alias",
      meta: QUIET_HEADER,
      cell: ({ row }) => (
        <IdCell
          value={row.original.key_alias || row.original.api_key}
          variant="plain"
          className="max-w-[12rem] font-sans text-sm"
          onClick={canOpenKeyInfo(row.original) ? () => void handleKeyClick(row.original) : undefined}
          tooltip={canOpenKeyInfo(row.original) ? undefined : t(KEY_NOT_IN_DATABASE_TOOLTIP)}
        />
      ),
    },
    spendColumn,
  ];
  const fullColumns = showTags ? [...baseColumns, tagsColumn, spendColumn] : [...baseColumns, spendColumn];
  const columns = compact ? compactColumns : fullColumns;

  const processedTopKeys = topKeys.map((k) => ({
    ...k,
    display_key_alias: k.key_alias && k.key_alias.length > 10 ? `${k.key_alias.slice(0, 10)}...` : k.key_alias || "-",
  }));

  return (
    <>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <Segmented
          label={t("usage.topKeys.limitLabel")}
          value={String(topKeysLimit)}
          options={LIMIT_OPTIONS}
          onChange={(limit) => setTopKeysLimit(Number(limit))}
        />
        <Segmented
          label={t("usage.topKeys.viewLabel")}
          value={viewMode}
          options={VIEW_OPTIONS.map(({ value, labelKey }) => ({ value, label: t(labelKey) }))}
          onChange={setViewMode}
        />
      </div>

      {viewMode === "chart" ? (
        <div className="relative max-h-[600px] overflow-y-auto">
          <BarChart
            className="cursor-pointer hover:opacity-90"
            style={{ height: Math.min(processedTopKeys.length, topKeysLimit) * 52 }}
            data={processedTopKeys}
            index="display_key_alias"
            categories={["spend"]}
            colors={[BAR_COLOR]}
            yAxisWidth={120}
            tickGap={5}
            layout="vertical"
            showLegend={false}
            valueFormatter={(value) => `$${formatNumberWithCommas(value, 2)}`}
            onValueChange={(item) => handleKeyClick(item)}
            showTooltip={true}
            customTooltip={(props) => {
              const item = props.payload?.[0]?.payload;
              return (
                <div className="relative z-floating max-w-xs rounded-lg border bg-popover px-3 py-2 text-xs shadow-lg">
                  <div className="grid gap-1">
                    <div>
                      <span className="text-muted-foreground">{t("usage.topKeys.chartTooltip.keyAlias")}</span>
                      <span className="break-all font-mono text-foreground">{item?.key_alias}</span>
                    </div>
                    <div>
                      <span className="text-muted-foreground">{t("usage.topKeys.chartTooltip.keyId")}</span>
                      <span className="break-all font-mono text-foreground">{item?.api_key}</span>
                    </div>
                    <div>
                      <span className="text-muted-foreground">{t("usage.topKeys.chartTooltip.spend")}</span>
                      <span className="font-medium tabular-nums text-foreground">
                        ${formatNumberWithCommas(item?.spend, 2)}
                      </span>
                    </div>
                  </div>
                </div>
              );
            }}
          />
        </div>
      ) : (
        <DataTable columns={columns} data={topKeys} isLoading={false} maxBodyHeight={600} size="compact" />
      )}

      {isModalOpen && selectedKey && keyData && (
        <div
          className="fixed inset-0 bg-black/50 flex items-center justify-center z-overlay"
          onClick={handleOutsideClick}
        >
          <div className="bg-card rounded-lg shadow-xl relative w-11/12 max-w-6xl max-h-[90vh] overflow-y-auto min-h-[750px]">
            {/* Close button */}
            <button
              onClick={handleClose}
              className="absolute top-4 right-4 text-muted-foreground hover:text-foreground focus:outline-hidden"
              aria-label={t("usage.topKeys.close")}
            >
              <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>

            {/* Content */}
            <div className="p-6 h-full">
              <KeyInfoView keyId={selectedKey} onClose={handleClose} keyData={keyData} teams={teams} />
            </div>
          </div>
        </div>
      )}
    </>
  );
};

export default TopKeyView;
