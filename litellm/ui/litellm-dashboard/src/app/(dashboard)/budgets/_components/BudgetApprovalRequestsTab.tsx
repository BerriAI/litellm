import React, { useCallback, useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { toast } from "@/lib/toast";
import BudgetApprovalDetailDrawer from "./BudgetApprovalDetailDrawer";
import BudgetApprovalQuotaBanner from "./BudgetApprovalQuotaBanner";
import {
  computeUtilizationPct,
  fetchBudgetIncreaseQuota,
  fetchBudgetIncreaseRequests,
  formatBudgetUsd,
  type BudgetEntityType,
  type BudgetIncreaseQuota,
  type BudgetIncreaseRequestItem,
  type BudgetRequestStatus,
} from "./budgetApprovalApi";

interface BudgetApprovalRequestsTabProps {
  accessToken: string | null;
  canModify: boolean;
}

const ENTITY_OPTIONS: readonly BudgetEntityType[] = ["key", "user", "team", "team_member", "organization"];
const STATUS_OPTIONS: readonly BudgetRequestStatus[] = [
  "pending_review",
  "approved",
  "denied",
  "autorouter_assigned",
];

const STATUS_BADGE_STYLES: Record<BudgetRequestStatus, string> = {
  pending_review: "bg-amber-100 text-amber-900",
  approved: "bg-emerald-100 text-emerald-900",
  denied: "bg-rose-100 text-rose-900",
  autorouter_assigned: "bg-indigo-100 text-indigo-900",
};

const BudgetApprovalRequestsTab: React.FC<BudgetApprovalRequestsTabProps> = ({ accessToken, canModify }) => {
  const { t } = useTranslation();
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [entityFilter, setEntityFilter] = useState<string>("all");
  const [requests, setRequests] = useState<BudgetIncreaseRequestItem[]>([]);
  const [quota, setQuota] = useState<BudgetIncreaseQuota | null>(null);
  const [loading, setLoading] = useState(false);
  const [selected, setSelected] = useState<BudgetIncreaseRequestItem | null>(null);

  const [refreshTick, setRefreshTick] = useState(0);

  const triggerRefresh = useCallback(() => {
    setRefreshTick((prev) => prev + 1);
  }, []);

  useEffect(() => {
    if (!accessToken) {
      return;
    }
    let cancelled = false;
    const run = async () => {
      try {
        const [listResp, quotaResp] = await Promise.all([
          fetchBudgetIncreaseRequests(accessToken, { status: statusFilter, entity_type: entityFilter }),
          fetchBudgetIncreaseQuota(accessToken),
        ]);
        if (cancelled) {
          return;
        }
        setRequests(listResp.data);
        setQuota(quotaResp);
      } catch {
        if (!cancelled) {
          toast.fromError(t("budgets.panel.approvals.table.loadFailed"));
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, [accessToken, entityFilter, refreshTick, statusFilter, t]);

  const renderRows = () => {
    if (loading && requests.length === 0) {
      return (
        <tr>
          <td colSpan={6} className="px-4 py-8 text-center text-muted-foreground">
            {t("budgets.panel.approvals.table.loading")}
          </td>
        </tr>
      );
    }
    if (requests.length === 0) {
      return (
        <tr>
          <td colSpan={6} className="px-4 py-8 text-center text-muted-foreground">
            {t("budgets.panel.approvals.table.empty")}
          </td>
        </tr>
      );
    }
    return requests.map((item) => {
      const pct = computeUtilizationPct(item.current_spend, item.current_max_budget);
      return (
        <tr key={item.request_id} className="hover:bg-muted/30">
          <td className="px-4 py-3">
            <div className="font-medium text-foreground">{item.entity_id}</div>
            <div className="text-xs text-muted-foreground">
              {t(`budgets.panel.approvals.entity.${item.entity_type}`)}
            </div>
          </td>
          <td className="px-4 py-3 text-muted-foreground">{item.submitted_by}</td>
          <td className="px-4 py-3">
            <div>{`${formatBudgetUsd(item.current_spend)} / ${formatBudgetUsd(item.current_max_budget)}`}</div>
            <div className="text-xs text-muted-foreground">
              {t("budgets.panel.approvals.table.utilization", { pct })}
            </div>
          </td>
          <td className="px-4 py-3 font-medium">{formatBudgetUsd(item.requested_max_budget)}</td>
          <td className="px-4 py-3">
            <span
              className={`inline-flex rounded-full px-2 py-0.5 text-xs font-medium ${STATUS_BADGE_STYLES[item.status]}`}
            >
              {t(`budgets.panel.approvals.status.${item.status}`)}
            </span>
          </td>
          <td className="px-4 py-3 text-right">
            <Button variant="outline" size="sm" onClick={() => setSelected(item)}>
              {item.status === "pending_review"
                ? t("budgets.panel.approvals.table.review")
                : t("budgets.panel.approvals.table.view")}
            </Button>
          </td>
        </tr>
      );
    });
  };

  return (
    <div className="flex flex-col gap-4 py-4">
      <BudgetApprovalQuotaBanner quota={quota} />

      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label={t("budgets.panel.approvals.filters.statusLabel")}
            value={statusFilter}
            onChange={(event) => setStatusFilter(event.target.value)}
            className="rounded-md border border-input bg-background px-3 py-1.5 text-sm"
          >
            <option value="all">{t("budgets.panel.approvals.filters.allStatuses")}</option>
            {STATUS_OPTIONS.map((status) => (
              <option key={status} value={status}>
                {t(`budgets.panel.approvals.status.${status}`)}
              </option>
            ))}
          </select>

          <select
            aria-label={t("budgets.panel.approvals.filters.entityLabel")}
            value={entityFilter}
            onChange={(event) => setEntityFilter(event.target.value)}
            className="rounded-md border border-input bg-background px-3 py-1.5 text-sm"
          >
            <option value="all">{t("budgets.panel.approvals.filters.allEntities")}</option>
            {ENTITY_OPTIONS.map((entityType) => (
              <option key={entityType} value={entityType}>
                {t(`budgets.panel.approvals.entity.${entityType}`)}
              </option>
            ))}
          </select>
        </div>

        <Button variant="outline" size="sm" onClick={triggerRefresh} disabled={loading}>
          <RefreshCw className={`size-4 ${loading ? "animate-spin" : ""}`} />
          {t("budgets.panel.approvals.filters.refresh")}
        </Button>
      </div>

      <div className={`grid gap-4 ${selected ? "lg:grid-cols-[minmax(0,1fr)_420px]" : ""}`}>
        <div className="overflow-x-auto rounded-lg border bg-card">
          <table className="w-full text-left text-sm">
            <thead className="border-b bg-muted/40 text-xs uppercase text-muted-foreground">
              <tr>
                <th className="px-4 py-3">{t("budgets.panel.approvals.table.entity")}</th>
                <th className="px-4 py-3">{t("budgets.panel.approvals.table.requester")}</th>
                <th className="px-4 py-3">{t("budgets.panel.approvals.table.spendCap")}</th>
                <th className="px-4 py-3">{t("budgets.panel.approvals.table.requested")}</th>
                <th className="px-4 py-3">{t("budgets.panel.approvals.table.status")}</th>
                <th className="px-4 py-3 text-right">{t("budgets.panel.approvals.table.actions")}</th>
              </tr>
            </thead>
            <tbody className="divide-y">{renderRows()}</tbody>
          </table>
        </div>

        {selected && (
          <BudgetApprovalDetailDrawer
            key={selected.request_id}
            accessToken={accessToken}
            request={selected}
            canModify={canModify}
            onClose={() => setSelected(null)}
            onDecided={triggerRefresh}
          />
        )}
      </div>
    </div>
  );
};

export default BudgetApprovalRequestsTab;
