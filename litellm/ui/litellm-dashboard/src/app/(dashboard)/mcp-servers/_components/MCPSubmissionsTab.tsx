"use client";

import React, { useState, useEffect, useCallback } from "react";
import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { useController } from "react-hook-form";
import type { ParseKeys } from "i18next";
import { Trans, useTranslation } from "react-i18next";
import {
  SearchIcon,
  CheckIcon,
  XIcon,
  AlertCircleIcon,
  ServerIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  SettingsIcon,
} from "lucide-react";
import {
  fetchMCPSubmissions,
  approveMCPServer,
  rejectMCPServer,
  getGeneralSettingsCall,
  updateConfigFieldSetting,
} from "@/components/networking";
import { canDecideSubmission, type McpPageAccess, roleMayApprove } from "./mcpAccess";
import { MCPServer, MCPSubmissionsSummary } from "@/components/mcp_tools/types";
import type { generalSettingsItem } from "@/app/(dashboard)/router-settings/_components/general_settings";
import { useZodForm } from "@/lib/forms/useZodForm";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import { toReviewNotes } from "./ConfirmDialog/mapper";
import { rejectionSchema } from "./ConfirmDialog/schema";
import { FIELD_GROUPS, MCP_REQUIRED_FIELD_DEFS, SETTINGS_KEY } from "./MCPStandardsSettings";
import { toSubmissionRulesValues, toggleRequiredField } from "./SubmissionRulesPanel/mapper";
import { submissionRulesSchema } from "./SubmissionRulesPanel/schema";

const DEFAULT_TRANSPORT = "sse";

// A reviewer may get only the host of an address, and the answer does not say when the rest was cut.
const isHostOnly = (url: string | null | undefined) => !!url && !url.split("//")[1]?.includes("/");

type MCPStatus = "active" | "pending_review" | "rejected";

const STATUS_FILTERS = ["all", "pending_review", "active", "rejected"] as const;
type StatusFilter = (typeof STATUS_FILTERS)[number];

const submissionFilterParsers = {
  sub_search: parseAsString.withDefault(""),
  sub_status: parseAsStringLiteral(STATUS_FILTERS).withDefault("all"),
};

const toStatusFilter = (value: string): StatusFilter | null =>
  STATUS_FILTERS.find((status) => status === value) ?? null;

const STATUS_CONFIG: Record<MCPStatus, { labelKey: ParseKeys; bg: string; text: string; dot: string }> = {
  active: {
    labelKey: "mcpServers.submissionsTab.status.active",
    bg: "bg-success/10",
    text: "text-success",
    dot: "bg-success",
  },
  pending_review: {
    labelKey: "mcpServers.submissionsTab.status.pendingReview",
    bg: "bg-warning/10",
    text: "text-warning",
    dot: "bg-warning",
  },
  rejected: {
    labelKey: "mcpServers.submissionsTab.status.rejected",
    bg: "bg-destructive/10",
    text: "text-destructive",
    dot: "bg-destructive",
  },
};

const EMPTY_SUMMARY: MCPSubmissionsSummary = {
  total: 0,
  pending_review: 0,
  active: 0,
  rejected: 0,
  items: [],
};

function formatDate(value: string | null | undefined): string {
  if (!value) return "—";
  try {
    const d = new Date(value);
    return isNaN(d.getTime()) ? value : d.toISOString().slice(0, 10);
  } catch {
    return value;
  }
}

function StatCard({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div className="bg-card border border-border rounded-lg px-4 py-3">
      <div className={`text-2xl font-bold ${color}`}>{value}</div>
      <div className="text-xs text-muted-foreground mt-0.5">{label}</div>
    </div>
  );
}

type ConfirmDialogProps = {
  action: "approve" | "reject";
  serverName: string;
  isCurrentlyActive?: boolean;
  onConfirm: (reviewNotes?: string) => void;
  onCancel: () => void;
};

function ConfirmDialog({ action, serverName, isCurrentlyActive, onConfirm, onCancel }: ConfirmDialogProps) {
  const { t } = useTranslation();
  const { control, getValues } = useZodForm(rejectionSchema, { defaultValues: { reviewNotes: "" } });
  const { field: reviewNotes } = useController({ control, name: "reviewNotes" });
  const isApprove = action === "approve";
  const rejectBody = isCurrentlyActive
    ? t("mcpServers.submissionsTab.confirmDialog.rejectBodyLive")
    : t("mcpServers.submissionsTab.confirmDialog.rejectBody");
  const handleConfirm = () => {
    if (isApprove) {
      onConfirm();
      return;
    }
    const draft = rejectionSchema.safeParse(getValues());
    if (draft.success) onConfirm(toReviewNotes(draft.data));
  };
  return (
    <div className="fixed inset-0 bg-black/30 flex items-center justify-center z-overlay">
      <div className="bg-card rounded-xl shadow-xl p-6 max-w-sm w-full mx-4">
        <div
          className={`w-10 h-10 rounded-full flex items-center justify-center mb-4 ${
            isApprove ? "bg-success/15" : "bg-destructive/15"
          }`}
        >
          {isApprove ? (
            <CheckIcon className="h-5 w-5 text-success" />
          ) : (
            <AlertCircleIcon className="h-5 w-5 text-destructive" />
          )}
        </div>
        <h3 className="text-base font-semibold text-foreground mb-1">
          {isApprove
            ? t("mcpServers.submissionsTab.confirmDialog.approveTitle")
            : t("mcpServers.submissionsTab.confirmDialog.rejectTitle")}
        </h3>
        <p className="text-sm text-muted-foreground mb-4">
          <Trans
            i18nKey={
              isApprove
                ? "mcpServers.submissionsTab.confirmDialog.approvePrompt"
                : "mcpServers.submissionsTab.confirmDialog.rejectPrompt"
            }
            components={{ name: <span className="font-medium text-foreground" />, server: <>{serverName}</> }}
          />{" "}
          {isApprove ? t("mcpServers.submissionsTab.confirmDialog.approveBody") : rejectBody}
        </p>
        {!isApprove && (
          <textarea
            placeholder={t("mcpServers.submissionsTab.confirmDialog.reasonPlaceholder")}
            value={reviewNotes.value}
            onChange={(e) => reviewNotes.onChange(e.target.value)}
            className="w-full border border-border rounded-md px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground focus:outline-hidden focus:ring-1 focus:ring-ring mb-4 resize-none"
            rows={3}
          />
        )}
        <div className="flex gap-3">
          <button
            type="button"
            onClick={onCancel}
            className="flex-1 border border-border text-foreground hover:bg-accent text-sm font-medium py-2 rounded-md transition-colors"
          >
            {t("mcpServers.submissionsTab.confirmDialog.cancel")}
          </button>
          <button
            type="button"
            onClick={handleConfirm}
            className={`flex-1 text-sm font-medium py-2 rounded-md transition-colors ${
              isApprove
                ? "bg-success text-success-foreground hover:bg-success/80"
                : "bg-destructive text-destructive-foreground hover:bg-destructive/80"
            }`}
          >
            {isApprove
              ? t("mcpServers.submissionsTab.confirmDialog.approve")
              : t("mcpServers.submissionsTab.confirmDialog.reject")}
          </button>
        </div>
      </div>
    </div>
  );
}

type SubmissionRulesPanelProps = {
  requiredFields: string[];
  onChange: (fields: string[]) => void;
  onSave: () => Promise<void>;
  isSaving: boolean;
  disabled: boolean;
};

function SubmissionRulesPanel({ requiredFields, onChange, onSave, isSaving, disabled }: SubmissionRulesPanelProps) {
  const { t } = useTranslation();
  const [expanded, setExpanded] = useState(false);
  const activeLabels = MCP_REQUIRED_FIELD_DEFS.filter((f) => requiredFields.includes(f.key));

  const toggle = (key: string) => {
    onChange(toggleRequiredField(requiredFields, key));
  };

  return (
    <div className="mb-5 border border-border rounded-lg bg-card overflow-hidden">
      <div
        className="flex items-center justify-between px-4 py-3 cursor-pointer select-none"
        onClick={() => setExpanded((v) => !v)}
      >
        <div className="flex items-center gap-2">
          <SettingsIcon className="h-4 w-4 text-muted-foreground" />
          <span className="text-sm font-semibold text-foreground">
            {t("mcpServers.submissionsTab.rulesPanel.title")}
          </span>
          {activeLabels.length > 0 ? (
            <span className="text-xs text-muted-foreground">
              {t("mcpServers.submissionsTab.rulesPanel.requiredFieldCount", { count: activeLabels.length })}
            </span>
          ) : (
            <span className="text-xs text-muted-foreground italic">
              {t("mcpServers.submissionsTab.rulesPanel.noRules")}
            </span>
          )}
        </div>
        <div className="flex items-center gap-3">
          {!expanded && activeLabels.length > 0 && (
            <div className="flex flex-wrap gap-1.5 max-w-md">
              {activeLabels.map((f) => (
                <span
                  key={f.key}
                  className="inline-flex items-center gap-1 text-xs bg-info/10 text-info border border-info/20 px-2 py-0.5 rounded-full"
                >
                  <CheckIcon className="h-3 w-3" />
                  {f.label}
                </span>
              ))}
            </div>
          )}
          {expanded ? (
            <ChevronUpIcon className="h-4 w-4 text-muted-foreground" />
          ) : (
            <ChevronDownIcon className="h-4 w-4 text-muted-foreground" />
          )}
        </div>
      </div>

      {expanded && (
        <div className="border-t border-border px-4 pt-4 pb-4">
          <p className="text-xs text-muted-foreground mb-4">{t("mcpServers.submissionsTab.rulesPanel.help")}</p>
          <div className="grid grid-cols-2 gap-x-8 gap-y-5">
            {FIELD_GROUPS.map((group) => (
              <div key={group.label}>
                <div className="text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-2">
                  {group.label}
                </div>
                <div className="space-y-2">
                  {group.fields.map((field) => {
                    const active = requiredFields.includes(field.key);
                    return (
                      <label key={field.key} className="flex items-start gap-2.5 cursor-pointer group">
                        <input
                          type="checkbox"
                          checked={active}
                          onChange={() => toggle(field.key)}
                          disabled={disabled}
                          className="mt-0.5 h-4 w-4 rounded-sm border-border text-info focus:ring-ring cursor-pointer"
                        />
                        <div>
                          <div className="text-sm font-medium text-foreground group-hover:text-info transition-colors">
                            {field.label}
                          </div>
                          <div className="text-xs text-muted-foreground">{field.description}</div>
                        </div>
                      </label>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
          <div className="mt-5 flex items-center gap-3">
            <button
              type="button"
              disabled={isSaving || disabled}
              onClick={async () => {
                await onSave();
                setExpanded(false);
              }}
              className="px-4 py-1.5 text-sm font-medium text-info-foreground bg-info hover:bg-info/80 disabled:opacity-50 rounded-md transition-colors"
            >
              {isSaving
                ? t("mcpServers.submissionsTab.rulesPanel.saving")
                : t("mcpServers.submissionsTab.rulesPanel.save")}
            </button>
            <button
              type="button"
              onClick={() => setExpanded(false)}
              className="px-4 py-1.5 text-sm font-medium text-muted-foreground hover:text-foreground border border-border rounded-md hover:bg-accent transition-colors"
            >
              {t("mcpServers.submissionsTab.rulesPanel.cancel")}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

type MCPServerCardProps = {
  server: MCPServer;
  canDecide: boolean;
  byRole: boolean;
  onApprove: () => void;
  onReject: () => void;
  requiredFields: string[];
};

type ComplianceCheck = {
  key: string;
  label: string;
  description: string;
  passed: boolean;
};

type CardReviewActionsProps = {
  approvalStatus: MCPStatus;
  canApprove: boolean;
  onApprove: () => void;
  onReject: () => void;
};

function CardReviewActions({ approvalStatus, canApprove, onApprove, onReject }: CardReviewActionsProps) {
  const { t } = useTranslation();
  return (
    <>
      {approvalStatus !== "rejected" && (
        <div className="flex items-center gap-2 shrink-0">
          {canApprove && approvalStatus !== "active" && (
            <button
              type="button"
              onClick={onApprove}
              className="text-xs bg-success hover:bg-success/80 text-success-foreground px-3 py-1.5 rounded-md transition-colors font-medium"
            >
              {t("mcpServers.submissionsTab.reviewActions.approve")}
            </button>
          )}
          <button
            type="button"
            onClick={onReject}
            className="text-xs border border-destructive/30 text-destructive hover:bg-destructive/10 px-3 py-1.5 rounded-md transition-colors font-medium"
          >
            {t("mcpServers.submissionsTab.reviewActions.reject")}
          </button>
        </div>
      )}
      {canApprove && approvalStatus === "rejected" && (
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onApprove}
            className="text-xs bg-success hover:bg-success/80 text-success-foreground px-3 py-1.5 rounded-md transition-colors font-medium"
          >
            {t("mcpServers.submissionsTab.reviewActions.reapprove")}
          </button>
        </div>
      )}
    </>
  );
}

type ComplianceChecksPanelProps = {
  checks: ComplianceCheck[];
  approvalStatus: MCPStatus;
  canDecide: boolean;
  canApprove: boolean;
  onApprove: () => void;
  onReject: () => void;
};

function ComplianceChecksPanel(props: ComplianceChecksPanelProps) {
  const { checks, approvalStatus, canDecide, canApprove, onApprove, onReject } = props;
  const { t } = useTranslation();
  const passCount = checks.filter((c) => c.passed).length;
  const failCount = checks.length - passCount;
  const allPassed = checks.length > 0 && failCount === 0;
  const awaitsApproval = approvalStatus !== "active" && approvalStatus !== "rejected";

  return (
    <div className="border-t border-border">
      <div
        className={`flex items-center gap-3 px-4 py-3 ${
          allPassed ? "bg-success/10 border-b border-success/15" : "bg-destructive/10 border-b border-destructive/15"
        }`}
      >
        <div
          className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 ${
            allPassed ? "bg-success" : "bg-destructive"
          }`}
        >
          {allPassed ? (
            <CheckIcon className="h-4 w-4 text-success-foreground" />
          ) : (
            <XIcon className="h-4 w-4 text-destructive-foreground" />
          )}
        </div>
        <div className="flex-1 min-w-0">
          <div className={`text-sm font-semibold leading-tight ${allPassed ? "text-success" : "text-destructive"}`}>
            {allPassed
              ? t("mcpServers.submissionsTab.compliance.allPassed")
              : t("mcpServers.submissionsTab.compliance.failedCount", { count: failCount })}
          </div>
          <div className="text-xs text-muted-foreground mt-0.5">
            {t("mcpServers.submissionsTab.compliance.summary", { passCount, failCount })}
          </div>
        </div>
        {canDecide && (
          <div className="flex items-center gap-2 shrink-0">
            {canApprove && awaitsApproval && (
              <button
                type="button"
                onClick={onApprove}
                className="text-xs bg-success hover:bg-success/80 text-success-foreground px-3 py-1.5 rounded-md transition-colors font-medium"
              >
                {t("mcpServers.submissionsTab.reviewActions.approve")}
              </button>
            )}
            {canApprove && approvalStatus === "rejected" && (
              <button
                type="button"
                onClick={onApprove}
                className="text-xs bg-success hover:bg-success/80 text-success-foreground px-3 py-1.5 rounded-md transition-colors font-medium"
              >
                {t("mcpServers.submissionsTab.reviewActions.reapprove")}
              </button>
            )}
            {approvalStatus !== "rejected" && (
              <button
                type="button"
                onClick={onReject}
                className="text-xs border border-destructive/30 text-destructive hover:bg-destructive/10 bg-card px-3 py-1.5 rounded-md transition-colors font-medium"
              >
                {t("mcpServers.submissionsTab.reviewActions.reject")}
              </button>
            )}
          </div>
        )}
      </div>

      <div className="divide-y divide-border">
        {checks.map((c) => (
          <div key={c.key} className="flex items-center gap-3 px-4 py-2.5">
            <div
              className={`w-5 h-5 rounded-full flex items-center justify-center shrink-0 ${
                c.passed ? "bg-success/15" : "bg-destructive/15"
              }`}
            >
              {c.passed ? (
                <CheckIcon className="h-3 w-3 text-success" />
              ) : (
                <XIcon className="h-3 w-3 text-destructive" />
              )}
            </div>
            <span className={`text-sm flex-1 ${c.passed ? "text-foreground" : "text-foreground"}`}>{c.label}</span>
            <span className={`text-xs ${c.passed ? "text-success" : "text-destructive"}`}>
              {c.passed
                ? t("mcpServers.submissionsTab.compliance.passes")
                : t("mcpServers.submissionsTab.compliance.missing")}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

function MCPServerCard(props: MCPServerCardProps) {
  const { server, canDecide, byRole, onApprove, onReject, requiredFields } = props;
  const { t } = useTranslation();
  const approvalStatus = (server.approval_status ?? "active") as MCPStatus;
  const statusCfg = STATUS_CONFIG[approvalStatus] ?? STATUS_CONFIG["active"];
  const canApprove = !byRole || roleMayApprove(server);
  const addressMayBeCut = byRole && approvalStatus === "pending_review" && isHostOnly(server.url);
  const address = server.url === "[hidden]" ? t("mcpServers.submissionsTab.card.addressHidden") : server.url;

  const checks: ComplianceCheck[] = MCP_REQUIRED_FIELD_DEFS.filter((f) => requiredFields.includes(f.key)).map((f) => ({
    key: f.key,
    label: f.label,
    description: f.description,
    passed: f.check(server),
  }));

  return (
    <div className="bg-card border border-border rounded-lg overflow-hidden">
      <div className="px-4 pt-4 pb-3">
        <div className="flex items-start justify-between gap-4">
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-2 mb-1.5">
              <span
                className={`inline-flex items-center gap-1.5 text-xs font-medium px-2 py-0.5 rounded-full ${statusCfg.bg} ${statusCfg.text}`}
              >
                <span className={`w-1.5 h-1.5 rounded-full ${statusCfg.dot}`} />
                {t(statusCfg.labelKey)}
              </span>
            </div>
            <h3 className="text-sm font-semibold text-foreground">
              {server.alias ?? server.server_name ?? server.server_id}
            </h3>
            {server.description && (
              <p className="text-xs text-muted-foreground mt-0.5 line-clamp-1">{server.description}</p>
            )}
            {server.url && (
              <div className="flex items-center gap-1.5 mt-1.5">
                <ServerIcon className="h-3.5 w-3.5 text-muted-foreground shrink-0" />
                <code className="text-xs text-muted-foreground font-mono truncate">{address}</code>
              </div>
            )}
            {server.skills_url && (
              <p className="text-xs text-muted-foreground mt-1 break-all">
                {t("mcpServers.submissionsTab.card.skillsLink", { link: server.skills_url })}
              </p>
            )}
            {addressMayBeCut && (
              <p className="text-xs text-muted-foreground mt-1">
                {t("mcpServers.submissionsTab.card.addressMayBeCut")}
              </p>
            )}
            <div className="flex items-center gap-3 mt-1.5 text-xs text-muted-foreground">
              <span>
                {t("mcpServers.submissionsTab.card.transport")}{" "}
                <span className="text-muted-foreground">{server.transport ?? DEFAULT_TRANSPORT}</span>
              </span>
              <span>·</span>
              <span>
                {t("mcpServers.submissionsTab.card.submittedBy")}{" "}
                <span className="text-muted-foreground">{server.submitted_by ?? "—"}</span>
              </span>
              <span>·</span>
              <span>{formatDate(server.submitted_at)}</span>
            </div>
            {approvalStatus === "rejected" && server.review_notes && (
              <p className="text-xs text-destructive mt-1.5">
                {t("mcpServers.submissionsTab.card.rejectionReason", { reason: server.review_notes })}
              </p>
            )}
          </div>
          {checks.length === 0 && canDecide && (
            <CardReviewActions
              approvalStatus={approvalStatus}
              canApprove={canApprove}
              onApprove={onApprove}
              onReject={onReject}
            />
          )}
        </div>
      </div>

      {checks.length > 0 && (
        <ComplianceChecksPanel
          checks={checks}
          approvalStatus={approvalStatus}
          canDecide={canDecide}
          canApprove={canApprove}
          onApprove={onApprove}
          onReject={onReject}
        />
      )}
    </div>
  );
}

interface MCPSubmissionsTabProps {
  accessToken: string | null;
  access: Pick<McpPageAccess, "isAdmin" | "isFullAdmin" | "canDecideSubmissions">;
  userId: string | null;
}

export function MCPSubmissionsTab({ accessToken, access, userId }: MCPSubmissionsTabProps) {
  const { isAdmin, isFullAdmin, canDecideSubmissions } = access;
  // Only a proxy admin decides whatever is stored. A role decides the submission it read, named by its updated_at.
  const byRole = !isFullAdmin && (canDecideSubmissions || !isAdmin);
  const seenAt = (server: MCPServer) => (byRole ? server.updated_at ?? undefined : undefined);
  const { t } = useTranslation();
  // The server's 403 does not say why, so a reviewer is told who can approve.
  const approveRefusal = (error: unknown) =>
    error instanceof ApiError && error.status === 403
      ? t("mcpServers.submissionsTab.toasts.proxyAdminApproves")
      : error;
  const [summary, setSummary] = useState<MCPSubmissionsSummary>(EMPTY_SUMMARY);
  const [{ sub_search: search, sub_status: statusFilter }, setSubmissionFilters] =
    useQueryStates(submissionFilterParsers);
  const [confirmAction, setConfirmAction] = useState<{
    serverId: string;
    serverName: string;
    action: "approve" | "reject";
    isCurrentlyActive?: boolean;
    seenAt?: string;
  } | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const { control, getValues, reset } = useZodForm(submissionRulesSchema, {
    defaultValues: toSubmissionRulesValues([]),
  });
  const { field: requiredFieldsField } = useController({ control, name: "requiredFields" });
  const requiredFields = requiredFieldsField.value;
  const [isSavingRules, setIsSavingRules] = useState(false);

  const fetchData = useCallback(async () => {
    if (!accessToken) {
      setIsLoading(false);
      return;
    }
    setIsLoading(true);
    setError(null);
    try {
      const [res, settings] = await Promise.all([
        fetchMCPSubmissions(accessToken),
        isAdmin
          ? getGeneralSettingsCall(accessToken).catch((err) => {
              console.warn("MCPSubmissionsTab: failed to load general settings, compliance rules will be empty:", err);
              return null;
            })
          : null,
      ]);
      setSummary(res);
      if (Array.isArray(settings)) {
        const row = settings.find((r: generalSettingsItem) => r.field_name === SETTINGS_KEY);
        if (row && Array.isArray(row.field_value)) {
          reset(toSubmissionRulesValues(row.field_value as string[]));
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : t("mcpServers.submissionsTab.errors.loadFailed"));
    } finally {
      setIsLoading(false);
    }
  }, [accessToken, isAdmin, reset, t]);

  useEffect(() => {
    fetchData();
  }, [fetchData]);

  const handleSaveRules = async () => {
    if (!accessToken) return;
    const draft = submissionRulesSchema.safeParse(getValues());
    if (!draft.success) return;
    setIsSavingRules(true);
    try {
      await updateConfigFieldSetting(accessToken, SETTINGS_KEY, draft.data.requiredFields);
      toast.success(t("mcpServers.submissionsTab.toasts.rulesSaved"));
    } catch {
      toast.fromError(t("mcpServers.submissionsTab.toasts.rulesSaveFailed"));
    } finally {
      setIsSavingRules(false);
    }
  };

  const filtered = summary.items.filter((s) => {
    if (statusFilter !== "all" && s.approval_status !== statusFilter) return false;
    if (search.trim()) {
      const q = search.toLowerCase();
      const name = (s.alias ?? s.server_name ?? s.server_id ?? "").toLowerCase();
      const url = (s.url ?? "").toLowerCase();
      return name.includes(q) || url.includes(q);
    }
    return true;
  });

  const showEmptyState = !isLoading && !error && filtered.length === 0;

  async function handleApprove(serverId: string, serverName: string, seenAt?: string) {
    if (!accessToken) return;
    try {
      await approveMCPServer(accessToken, serverId, seenAt);
      await fetchData();
      toast.success(t("mcpServers.submissionsTab.toasts.approved", { serverName }));
    } catch (error) {
      toast.fromError(seenAt ? approveRefusal(error) : t("mcpServers.submissionsTab.toasts.approveFailed"));
      if (seenAt) await fetchData();
    } finally {
      setConfirmAction(null);
    }
  }

  async function handleReject(serverId: string, serverName: string, reviewNotes?: string, seenAt?: string) {
    if (!accessToken) return;
    try {
      await rejectMCPServer(accessToken, serverId, reviewNotes, seenAt);
      await fetchData();
      toast.success(t("mcpServers.submissionsTab.toasts.rejected", { serverName }));
    } catch (error) {
      // A role's refusal says who can decide instead, so it is shown as the server wrote it.
      toast.fromError(seenAt ? error : t("mcpServers.submissionsTab.toasts.rejectFailed"));
      if (seenAt) await fetchData();
    } finally {
      setConfirmAction(null);
    }
  }

  return (
    <div className="p-6">
      {isAdmin && (
        <SubmissionRulesPanel
          requiredFields={requiredFields}
          onChange={requiredFieldsField.onChange}
          onSave={handleSaveRules}
          isSaving={isSavingRules}
          disabled={isLoading}
        />
      )}

      <div className="grid grid-cols-4 gap-4 mb-6">
        <StatCard label={t("mcpServers.submissionsTab.stats.total")} value={summary.total} color="text-foreground" />
        <StatCard
          label={t("mcpServers.submissionsTab.status.pendingReview")}
          value={summary.pending_review}
          color="text-warning"
        />
        <StatCard label={t("mcpServers.submissionsTab.status.active")} value={summary.active} color="text-success" />
        <StatCard
          label={t("mcpServers.submissionsTab.status.rejected")}
          value={summary.rejected}
          color="text-destructive"
        />
      </div>

      <div className="flex items-center gap-3 mb-5">
        <div className="relative flex-1 max-w-xs">
          <SearchIcon className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
          <input
            type="text"
            placeholder={t("mcpServers.submissionsTab.filters.searchPlaceholder")}
            value={search}
            onChange={(e) => void setSubmissionFilters({ sub_search: e.target.value })}
            className="w-full pl-9 pr-4 py-2 border border-border rounded-md text-sm text-foreground placeholder:text-muted-foreground focus:outline-hidden focus:ring-1 focus:ring-ring focus:border-info"
          />
        </div>
        <select
          value={statusFilter}
          onChange={(e) => void setSubmissionFilters({ sub_status: toStatusFilter(e.target.value) })}
          className="border border-border rounded-md px-3 py-2 text-sm text-foreground focus:outline-hidden focus:ring-1 focus:ring-ring focus:border-info bg-card"
        >
          <option value="all">{t("mcpServers.submissionsTab.filters.allStatuses")}</option>
          <option value="pending_review">{t("mcpServers.submissionsTab.status.pendingReview")}</option>
          <option value="active">{t("mcpServers.submissionsTab.status.active")}</option>
          <option value="rejected">{t("mcpServers.submissionsTab.status.rejected")}</option>
        </select>
      </div>

      <div className="space-y-3">
        {isLoading && (
          <div className="text-center py-12 text-muted-foreground text-sm">
            {t("mcpServers.submissionsTab.loading")}
          </div>
        )}
        {error && <div className="text-center py-12 text-destructive text-sm">{error}</div>}
        {showEmptyState && (
          <div className="text-center py-12 text-muted-foreground text-sm">{t("mcpServers.submissionsTab.empty")}</div>
        )}
        {!isLoading &&
          !error &&
          filtered.map((server) => (
            <MCPServerCard
              key={server.server_id}
              server={server}
              canDecide={byRole ? canDecideSubmission(server, access, userId) : isAdmin}
              byRole={byRole}
              requiredFields={requiredFields}
              onApprove={() => {
                const approveAction: NonNullable<typeof confirmAction> = {
                  serverId: server.server_id,
                  serverName: server.alias ?? server.server_name ?? server.server_id,
                  action: "approve",
                  seenAt: seenAt(server),
                };
                setConfirmAction(approveAction);
              }}
              onReject={() => {
                const rejectAction: NonNullable<typeof confirmAction> = {
                  serverId: server.server_id,
                  serverName: server.alias ?? server.server_name ?? server.server_id,
                  action: "reject",
                  isCurrentlyActive: server.approval_status === "active",
                  seenAt: seenAt(server),
                };
                setConfirmAction(rejectAction);
              }}
            />
          ))}
      </div>

      {confirmAction && (
        <ConfirmDialog
          action={confirmAction.action}
          serverName={confirmAction.serverName}
          isCurrentlyActive={confirmAction.isCurrentlyActive}
          onConfirm={(reviewNotes) =>
            confirmAction.action === "approve"
              ? handleApprove(confirmAction.serverId, confirmAction.serverName, confirmAction.seenAt)
              : handleReject(confirmAction.serverId, confirmAction.serverName, reviewNotes, confirmAction.seenAt)
          }
          onCancel={() => setConfirmAction(null)}
        />
      )}
    </div>
  );
}
