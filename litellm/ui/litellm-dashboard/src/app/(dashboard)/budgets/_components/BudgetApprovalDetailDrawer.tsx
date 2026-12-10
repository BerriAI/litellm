import React, { useEffect, useState } from "react";
import { CheckCircle2, Route, Sparkles, X, XCircle } from "lucide-react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { toast } from "@/lib/toast";
import {
  approveBudgetIncreaseRequest,
  assignAutorouterBudgetRequest,
  DEMO_LENS_INSIGHTS,
  denyBudgetIncreaseRequest,
  fetchBudgetIncreaseChartBlobUrl,
  fetchBudgetIncreaseInsights,
  formatBudgetUsd,
  type BudgetIncreaseRequestItem,
  type LensSpendInsightsPayload,
} from "./budgetApprovalApi";

interface BudgetApprovalDetailDrawerProps {
  accessToken: string | null;
  request: BudgetIncreaseRequestItem;
  canModify: boolean;
  onClose: () => void;
  onDecided: () => void;
}

interface LensSectionProps {
  lensConnected: boolean;
  insights: LensSpendInsightsPayload;
}

const LensInsightsSection: React.FC<LensSectionProps> = ({ lensConnected, insights }) => {
  const { t } = useTranslation();
  const topModel = insights.model_mix?.[0];

  return (
    <section className="rounded-lg border border-indigo-200/80 bg-indigo-50/40 p-4">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 font-medium text-indigo-950">
          <Sparkles className="size-4 text-indigo-600" />
          <span>{t("budgets.panel.approvals.detail.lensTitle")}</span>
        </div>
        <span
          className={`rounded-full px-2 py-0.5 text-xs font-medium ${
            lensConnected ? "bg-emerald-100 text-emerald-800" : "bg-indigo-100 text-indigo-800"
          }`}
        >
          {lensConnected
            ? t("budgets.panel.approvals.detail.lensLiveBadge")
            : t("budgets.panel.approvals.detail.lensDemoBadge")}
        </span>
      </div>
      {!lensConnected && (
        <p className="mt-1 text-xs text-indigo-900/80">{t("budgets.panel.approvals.detail.lensDemoNotice")}</p>
      )}
      {insights.recommendation_reason && (
        <p className="mt-2 text-sm text-slate-800">{insights.recommendation_reason}</p>
      )}
      <dl className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
        <div className="rounded bg-white/80 p-2">
          <dt className="text-muted-foreground">{t("budgets.panel.approvals.detail.lensScore")}</dt>
          <dd className="font-semibold text-slate-900">
            {insights.ai_utilization_score != null ? `${insights.ai_utilization_score}/100` : "—"}
          </dd>
        </div>
        <div className="rounded bg-white/80 p-2">
          <dt className="text-muted-foreground">{t("budgets.panel.approvals.detail.lensWaste")}</dt>
          <dd className="font-semibold text-slate-900">
            {insights.avoidable_waste_pct != null ? `${insights.avoidable_waste_pct}%` : "—"}
          </dd>
        </div>
        <div className="rounded bg-white/80 p-2">
          <dt className="text-muted-foreground">{t("budgets.panel.approvals.detail.lensCache")}</dt>
          <dd className="font-semibold text-slate-900">
            {insights.cache_hit_pct != null ? `${insights.cache_hit_pct}%` : "—"}
          </dd>
        </div>
        <div className="rounded bg-white/80 p-2">
          <dt className="text-muted-foreground">{t("budgets.panel.approvals.detail.lensSessions")}</dt>
          <dd className="font-semibold text-slate-900">{insights.sessions ?? "—"}</dd>
        </div>
        {topModel && (
          <div className="col-span-2 rounded bg-white/80 p-2">
            <dt className="text-muted-foreground">{t("budgets.panel.approvals.detail.lensTopModel")}</dt>
            <dd className="font-semibold text-slate-900">{`${topModel.model} (${topModel.pct}%)`}</dd>
          </div>
        )}
      </dl>
    </section>
  );
};

interface DecisionActionsProps {
  request: BudgetIncreaseRequestItem;
  canModify: boolean;
  submitting: boolean;
  customCap: string;
  autorouterModel: string;
  denyReason: string;
  onCustomCapChange: (value: string) => void;
  onAutorouterChange: (value: string) => void;
  onDenyReasonChange: (value: string) => void;
  onApprove: () => void;
  onAssignAutorouter: () => void;
  onDeny: () => void;
}

const DecisionActionsSection: React.FC<DecisionActionsProps> = ({
  request,
  canModify,
  submitting,
  customCap,
  autorouterModel,
  denyReason,
  onCustomCapChange,
  onAutorouterChange,
  onDenyReasonChange,
  onApprove,
  onAssignAutorouter,
  onDeny,
}) => {
  const { t } = useTranslation();

  if (request.status !== "pending_review") {
    return (
      <p className="rounded-md bg-slate-50 px-3 py-2 text-xs text-muted-foreground">
        {t("budgets.panel.approvals.detail.decisionSummary", { actor: request.reviewed_by ?? "admin" })}
      </p>
    );
  }

  if (!canModify) {
    return (
      <p className="rounded-md bg-slate-50 px-3 py-2 text-xs text-muted-foreground">
        {t("budgets.panel.approvals.detail.readOnlyNotice")}
      </p>
    );
  }

  return (
    <div className="space-y-4 border-t pt-4">
      <div className="space-y-2">
        <label htmlFor="budget-approval-cap" className="block text-xs font-medium text-slate-700">
          {t("budgets.panel.approvals.detail.customCapLabel")}
        </label>
        <div className="flex gap-2">
          <input
            id="budget-approval-cap"
            type="number"
            min="0"
            step="any"
            value={customCap}
            onChange={(event) => onCustomCapChange(event.target.value)}
            className="w-full rounded-md border border-input bg-background px-3 py-1.5 text-sm"
          />
          <Button onClick={onApprove} disabled={submitting}>
            <CheckCircle2 className="size-4" />
            {t("budgets.panel.approvals.detail.approveButton")}
          </Button>
        </div>
      </div>

      {request.entity_type !== "team_member" && (
        <div className="space-y-2">
          <label htmlFor="budget-approval-autorouter" className="block text-xs font-medium text-slate-700">
            {t("budgets.panel.approvals.detail.autorouterLabel")}
          </label>
          <div className="flex gap-2">
            <input
              id="budget-approval-autorouter"
              type="text"
              value={autorouterModel}
              onChange={(event) => onAutorouterChange(event.target.value)}
              placeholder={t("budgets.panel.approvals.detail.autorouterPlaceholder")}
              className="w-full rounded-md border border-input bg-background px-3 py-1.5 text-sm"
            />
            <Button variant="outline" onClick={onAssignAutorouter} disabled={submitting || !autorouterModel.trim()}>
              <Route className="size-4" />
              {t("budgets.panel.approvals.detail.autorouterButton")}
            </Button>
          </div>
        </div>
      )}

      <div className="space-y-2">
        <label htmlFor="budget-approval-deny-reason" className="block text-xs font-medium text-slate-700">
          {t("budgets.panel.approvals.detail.denyReasonLabel")}
        </label>
        <div className="flex gap-2">
          <input
            id="budget-approval-deny-reason"
            type="text"
            value={denyReason}
            onChange={(event) => onDenyReasonChange(event.target.value)}
            placeholder={t("budgets.panel.approvals.detail.denyReasonPlaceholder")}
            className="w-full rounded-md border border-input bg-background px-3 py-1.5 text-sm"
          />
          <Button variant="destructive" onClick={onDeny} disabled={submitting}>
            <XCircle className="size-4" />
            {t("budgets.panel.approvals.detail.denyButton")}
          </Button>
        </div>
      </div>
    </div>
  );
};

const BudgetApprovalDetailDrawer: React.FC<BudgetApprovalDetailDrawerProps> = ({
  accessToken,
  request,
  canModify,
  onClose,
  onDecided,
}) => {
  const { t } = useTranslation();
  const [lensConnected, setLensConnected] = useState(false);
  const [insights, setInsights] = useState<LensSpendInsightsPayload>(DEMO_LENS_INSIGHTS);
  const [chartUrl, setChartUrl] = useState<string | null>(null);
  const [customCap, setCustomCap] = useState(() => String(request.requested_max_budget));
  const [autorouterModel, setAutorouterModel] = useState("");
  const [denyReason, setDenyReason] = useState("");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!accessToken) {
      return;
    }
    let cancelled = false;
    let createdBlobUrl: string | null = null;

    const loadContext = async () => {
      const [insightsResp, blobUrl] = await Promise.all([
        fetchBudgetIncreaseInsights(accessToken, request.request_id),
        fetchBudgetIncreaseChartBlobUrl(accessToken, request.request_id),
      ]);
      if (cancelled) {
        if (blobUrl) {
          URL.revokeObjectURL(blobUrl);
        }
        return;
      }
      createdBlobUrl = blobUrl;
      setLensConnected(insightsResp.lens_connected);
      setInsights(insightsResp.lens_connected && insightsResp.insights ? insightsResp.insights : DEMO_LENS_INSIGHTS);
      setChartUrl(blobUrl);
    };

    void loadContext();
    return () => {
      cancelled = true;
      if (createdBlobUrl) {
        URL.revokeObjectURL(createdBlobUrl);
      }
    };
  }, [accessToken, request.request_id]);

  const runDecision = async (action: () => Promise<unknown>, successKey: string) => {
    if (!accessToken) {
      return;
    }
    setSubmitting(true);
    try {
      await action();
      toast.success(t(successKey));
      onDecided();
      onClose();
    } catch {
      toast.fromError(t("budgets.panel.approvals.detail.toastActionFailed"));
    } finally {
      setSubmitting(false);
    }
  };

  const handleApprove = () => {
    const parsed = Number(customCap);
    const override = Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
    void runDecision(
      () => approveBudgetIncreaseRequest(accessToken ?? "", request.request_id, override),
      "budgets.panel.approvals.detail.toastApproved",
    );
  };

  const handleAssignAutorouter = () => {
    void runDecision(
      () => assignAutorouterBudgetRequest(accessToken ?? "", request.request_id, autorouterModel),
      "budgets.panel.approvals.detail.toastAutorouter",
    );
  };

  const handleDeny = () => {
    void runDecision(
      () => denyBudgetIncreaseRequest(accessToken ?? "", request.request_id, denyReason),
      "budgets.panel.approvals.detail.toastDenied",
    );
  };

  return (
    <aside
      aria-label={t("budgets.panel.approvals.detail.title")}
      className="flex flex-col gap-4 rounded-lg border bg-card p-5 shadow-sm"
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="text-base font-semibold text-foreground">{t("budgets.panel.approvals.detail.title")}</h3>
          <p className="text-xs text-muted-foreground">
            {`${t(`budgets.panel.approvals.entity.${request.entity_type}`)} · ${request.entity_id}`}
          </p>
        </div>
        <Button
          variant="ghost"
          size="icon"
          aria-label={t("budgets.panel.approvals.detail.close")}
          onClick={onClose}
        >
          <X className="size-4" />
        </Button>
      </div>

      <dl className="grid grid-cols-3 gap-2 text-xs">
        <div className="rounded-md border p-2.5">
          <dt className="text-muted-foreground">{t("budgets.panel.approvals.detail.currentSpend")}</dt>
          <dd className="mt-0.5 text-sm font-semibold">{formatBudgetUsd(request.current_spend)}</dd>
        </div>
        <div className="rounded-md border p-2.5">
          <dt className="text-muted-foreground">{t("budgets.panel.approvals.detail.currentCap")}</dt>
          <dd className="mt-0.5 text-sm font-semibold">{formatBudgetUsd(request.current_max_budget)}</dd>
        </div>
        <div className="rounded-md border p-2.5">
          <dt className="text-muted-foreground">{t("budgets.panel.approvals.detail.requestedCap")}</dt>
          <dd className="mt-0.5 text-sm font-semibold">{formatBudgetUsd(request.requested_max_budget)}</dd>
        </div>
      </dl>

      <div className="text-sm">
        <p className="text-xs font-medium text-muted-foreground">{t("budgets.panel.approvals.detail.justification")}</p>
        <p className="mt-1 rounded-md bg-muted/40 p-2.5 text-foreground">{request.justification}</p>
      </div>

      <LensInsightsSection lensConnected={lensConnected} insights={insights} />

      <section className="space-y-1.5">
        <p className="text-xs font-medium text-muted-foreground">
          {t("budgets.panel.approvals.detail.usageChartTitle")}
        </p>
        {chartUrl ? (
          <img
            src={chartUrl}
            alt={t("budgets.panel.approvals.detail.usageChartAlt", { entity: request.entity_id })}
            className="w-full rounded-md border"
          />
        ) : (
          <p className="rounded-md border border-dashed p-3 text-center text-xs text-muted-foreground">
            {t("budgets.panel.approvals.detail.usageChartUnavailable")}
          </p>
        )}
      </section>

      <DecisionActionsSection
        request={request}
        canModify={canModify}
        submitting={submitting}
        customCap={customCap}
        autorouterModel={autorouterModel}
        denyReason={denyReason}
        onCustomCapChange={setCustomCap}
        onAutorouterChange={setAutorouterModel}
        onDenyReasonChange={setDenyReason}
        onApprove={handleApprove}
        onAssignAutorouter={handleAssignAutorouter}
        onDeny={handleDeny}
      />
    </aside>
  );
};

export default BudgetApprovalDetailDrawer;
