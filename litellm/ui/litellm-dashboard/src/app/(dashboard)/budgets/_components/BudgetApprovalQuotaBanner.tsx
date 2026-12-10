import React from "react";
import { ShieldCheck, Sparkles } from "lucide-react";
import { useTranslation } from "react-i18next";

import type { BudgetIncreaseQuota } from "./budgetApprovalApi";

interface BudgetApprovalQuotaBannerProps {
  quota: BudgetIncreaseQuota | null;
}

const BudgetApprovalQuotaBanner: React.FC<BudgetApprovalQuotaBannerProps> = ({ quota }) => {
  const { t } = useTranslation();
  if (!quota) {
    return null;
  }

  if (quota.is_enterprise) {
    return (
      <div
        role="status"
        className="flex items-center justify-between gap-3 rounded-lg border border-emerald-200 bg-emerald-50/70 px-4 py-3 text-sm text-emerald-950"
      >
        <div className="flex items-center gap-2.5">
          <ShieldCheck className="size-4 shrink-0 text-emerald-600" />
          <div>
            <p className="font-medium">{t("budgets.panel.approvals.quota.enterpriseTitle")}</p>
            <p className="text-xs text-emerald-800">{t("budgets.panel.approvals.quota.enterpriseDescription")}</p>
          </div>
        </div>
      </div>
    );
  }

  const used = quota.used_all_time ?? 0;
  const limit = quota.limit_all_time ?? 10;
  const remaining = quota.remaining ?? Math.max(0, limit - used);
  const exhausted = remaining === 0;

  return (
    <div
      role="status"
      className={`flex items-center justify-between gap-3 rounded-lg border px-4 py-3 text-sm ${
        exhausted
          ? "border-amber-300 bg-amber-50 text-amber-950"
          : "border-slate-200 bg-slate-50 text-slate-900"
      }`}
    >
      <div className="flex items-center gap-2.5">
        <Sparkles className={`size-4 shrink-0 ${exhausted ? "text-amber-600" : "text-indigo-600"}`} />
        <div>
          <p className="font-medium">{t("budgets.panel.approvals.quota.ossTitle", { used, limit })}</p>
          <p className="text-xs text-muted-foreground">
            {quota.upgrade_message ??
              (exhausted
                ? t("budgets.panel.approvals.quota.ossExhausted")
                : t("budgets.panel.approvals.quota.ossRemaining", { remaining }))}
          </p>
        </div>
      </div>
    </div>
  );
};

export default BudgetApprovalQuotaBanner;
