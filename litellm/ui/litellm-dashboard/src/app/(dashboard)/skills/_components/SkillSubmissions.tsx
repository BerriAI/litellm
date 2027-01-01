import { displayTimestamp } from "@/i18n/displayDate";
import { useState } from "react";
import { useQuery, type QueryKey } from "@tanstack/react-query";
import { Controller } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { downloadBlob } from "@/components/EntityUsageExport/utils";
import {
  downloadSkillSubmission,
  getSkillSubmission,
  listSkillSubmissions,
  reviewSkillSubmission,
  withdrawSkillSubmission,
} from "@/components/networking";
import type { SkillHubSkill, SkillSubmission } from "@/components/claude_code_plugins/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { useUrlTableState, type UrlTableStateOptions } from "@/components/shared/DataTable/useUrlTableState";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toSkillReviewPayload } from "./skill-review/mapper";
import { skillReviewSchema } from "./skill-review/schema";
import SkillScanPanel from "./SkillScanPanel";
import { toast } from "@/lib/toast";
import AddPluginForm from "./add_plugin_form";
import { useUserIdentityLookup, userIdentityLabel } from "@/app/(dashboard)/hooks/users/useUsers";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";

const METADATA_FIELDS = [
  "name",
  "version",
  "description",
  "source",
  "author",
  "category",
  "homepage",
  "keywords",
  "domain",
  "namespace",
  "visibility",
] as const;

const displayValue = (value: unknown): string => {
  if (value === null || value === undefined || value === "") return "";
  return typeof value === "object" ? JSON.stringify(value, null, 2) : String(value);
};

const STATUS_CLASSES = {
  pending_review: "border-warning/30 text-warning",
  approved: "border-success/30 text-success",
  rejected: "border-destructive/30 text-destructive",
  withdrawn: "border-muted text-muted-foreground",
};

const SUBMISSION_TABLE_STATE: UrlTableStateOptions<never> = {
  keyPrefix: "submissions_",
  defaultPageSize: 20,
  maxPageSize: 100,
  sortFields: ["created_at"],
  defaultSort: { id: "created_at", desc: true },
  filterColumns: [],
};

function SubmissionStatus({ status }: { status: SkillSubmission["status"] }) {
  const { t } = useTranslation();
  return (
    <Badge variant="outline" className={STATUS_CLASSES[status]}>
      {t(`skills.submissions.status.${status}`)}
    </Badge>
  );
}

function SubmissionSummary({
  submission,
  scope,
}: {
  submission: SkillSubmission;
  scope: Pick<SubmissionReviewProps, "accessToken" | "userRole" | "isViewOnly">;
}) {
  const { t, i18n: locale } = useTranslation();
  const users = useUserIdentityLookup([submission.submitted_by, submission.reviewed_by], scope);
  const reviewed = submission.status === "approved" || submission.status === "rejected";
  return (
    <>
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <SubmissionStatus status={submission.status} />
        <span>{t(`skills.submissions.operation.${submission.operation}`)}</span>
        <span className="text-muted-foreground" title={submission.submitted_by}>
          {t("skills.submissions.submittedBy", { name: userIdentityLabel(submission.submitted_by, users) })}
        </span>
      </div>
      {submission.status === "pending_review" && (
        <p className="text-sm text-muted-foreground">{t("skills.submissions.pendingNotice")}</p>
      )}
      {submission.rejection_reason && (
        <p className="text-sm text-destructive">
          {t("skills.submissions.rejectionReason", { reason: submission.rejection_reason })}
        </p>
      )}
      {submission.reviewed_at && reviewed && (
        <p className="text-sm text-muted-foreground" title={submission.reviewed_by ?? undefined}>
          {t(submission.status === "approved" ? "skills.submissions.approvedBy" : "skills.submissions.rejectedBy", {
            name: userIdentityLabel(submission.reviewed_by, users),
            date: displayTimestamp(new Date(submission.reviewed_at), locale.language),
          })}
        </p>
      )}
    </>
  );
}

function SubmissionComparison({
  submission,
  current,
  onDownload,
  downloading,
}: {
  submission: SkillSubmission;
  current?: SkillHubSkill | null;
  onDownload: () => Promise<void>;
  downloading: boolean;
}) {
  const { t } = useTranslation();
  return (
    <>
      {!current && <p className="text-sm text-muted-foreground">{t("skills.submissions.noCurrent")}</p>}
      <div className="overflow-x-auto">
        <table className="w-full table-fixed border-collapse text-sm">
          <thead>
            <tr className="border-b">
              <th className="w-1/5 p-2 text-left">{t("skills.submissions.field")}</th>
              <th className="p-2 text-left">{t("skills.submissions.current")}</th>
              <th className="p-2 text-left">{t("skills.submissions.proposed")}</th>
            </tr>
          </thead>
          <tbody>
            {METADATA_FIELDS.map((field) => (
              <tr key={field} className="border-b align-top">
                <th className="p-2 text-left font-medium">{t(`skills.submissions.fields.${field}`)}</th>
                <td className="p-2">
                  <pre className="whitespace-pre-wrap break-words font-mono text-xs">
                    {displayValue(current?.[field]) || t("skills.submissions.notSet")}
                  </pre>
                </td>
                <td className="p-2">
                  <pre className="whitespace-pre-wrap break-words font-mono text-xs">
                    {field === "version" && submission.operation === "update" && !submission.proposal.version
                      ? t("skills.submissions.nextPatchVersion")
                      : displayValue(submission.proposal[field]) || t("skills.submissions.notSet")}
                  </pre>
                </td>
              </tr>
            ))}
            <tr className="border-b align-top">
              <th className="p-2 text-left font-medium">{t("skills.submissions.fields.agent_skill")}</th>
              <td className="p-2 text-muted-foreground">{t("skills.submissions.descriptorUnavailable")}</td>
              <td className="p-2">
                <pre className="whitespace-pre-wrap break-words font-mono text-xs">
                  {displayValue(submission.proposal.agent_skill) || t("skills.submissions.notSet")}
                </pre>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      {submission.has_archive && (
        <Button variant="outline" onClick={onDownload} disabled={downloading}>
          {t(downloading ? "skills.submissions.downloading" : "skills.submissions.download")}
        </Button>
      )}
    </>
  );
}

interface SubmissionReviewProps {
  userRole: string;
  isViewOnly: boolean;
  id: string;
  accessToken: string;
  queryScope: QueryKey;
  canReview: boolean;
  canWrite: boolean;
  onClose: () => void;
  onChanged: () => Promise<void>;
}

function SubmissionReview({
  userRole,
  isViewOnly,
  id,
  accessToken,
  queryScope,
  canReview,
  canWrite,
  onClose,
  onChanged,
}: SubmissionReviewProps) {
  const { t } = useTranslation();
  const { control, getValues } = useZodForm(skillReviewSchema, { defaultValues: { reason: "" } });
  const [busy, setBusy] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState<SkillSubmission | null>(null);
  const [withdrawing, setWithdrawing] = useState<SkillSubmission | null>(null);
  const [approvalVisibility, setApprovalVisibility] = useState<"public" | "private" | null>(null);
  const detailOptions = {
    queryKey: [...queryScope, "submission", id],
    queryFn: () => getSkillSubmission(accessToken, id),
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  };
  const detail = useQuery(detailOptions);
  const { submission, current_skill: current } = detail.data ?? {};
  const finalVisibility = approvalVisibility ?? submission?.proposal.visibility ?? current?.visibility ?? "public";
  const canDecide = canReview && submission?.status === "pending_review";
  const actionsDisabled = busy || detail.isFetching || detail.isError;
  const review = async (action: "approve" | "reject") => {
    if (!canDecide || !submission || busy) return;
    setBusy(true);
    setError(null);
    try {
      await reviewSkillSubmission(
        accessToken,
        id,
        action,
        toSkillReviewPayload(skillReviewSchema.parse(getValues()), action, submission.revision, finalVisibility),
      );
      onClose();
      await onChanged();
      toast.success(t(action === "approve" ? "skills.submissions.approved" : "skills.submissions.rejected"));
    } catch (err) {
      setError(err instanceof Error ? err.message : t("skills.submissions.actionFailed"));
      await onChanged();
    } finally {
      setBusy(false);
    }
  };
  const withdraw = async () => {
    if (!withdrawing || busy) return;
    setBusy(true);
    setError(null);
    try {
      await withdrawSkillSubmission(accessToken, withdrawing);
      setWithdrawing(null);
      onClose();
      await onChanged();
      toast.success(t("skills.submissions.withdrawn"));
    } catch (err) {
      setError(err instanceof Error ? err.message : t("skills.submissions.actionFailed"));
      setWithdrawing(null);
      await onChanged();
    } finally {
      setBusy(false);
    }
  };
  const download = async () => {
    if (!submission || downloading) return;
    setDownloading(true);
    setError(null);
    try {
      downloadBlob(await downloadSkillSubmission(accessToken, id), `${submission.skill_name}.zip`);
    } catch (err) {
      setError(err instanceof Error ? err.message : t("skills.submissions.downloadFailed"));
    } finally {
      setDownloading(false);
    }
  };
  return (
    <>
      <Dialog open={!editing && !withdrawing} onOpenChange={(open) => !open && !busy && onClose()}>
        <DialogContent className="top-8 max-h-[calc(100dvh-4rem)] translate-y-0 overflow-y-auto sm:max-w-[960px]">
          <DialogHeader>
            <DialogTitle>{t("skills.submissions.reviewTitle", { name: submission?.skill_name ?? "" })}</DialogTitle>
          </DialogHeader>
          {detail.isPending && <p>{t("skills.submissions.loading")}</p>}
          {detail.isError && (
            <div role="alert" className="text-destructive">
              {t("skills.submissions.loadFailed")}
              <Button variant="link" onClick={() => void detail.refetch()}>
                {t("skills.submissions.retry")}
              </Button>
            </div>
          )}
          {submission && (
            <>
              <SubmissionSummary submission={submission} scope={{ accessToken, userRole, isViewOnly }} />
              <SubmissionComparison
                submission={submission}
                current={current}
                onDownload={download}
                downloading={downloading}
              />
              {canWrite && submission.can_edit && (
                <div className="flex gap-2">
                  <Button variant="outline" disabled={actionsDisabled} onClick={() => setEditing(submission)}>
                    {t("skills.submissions.edit")}
                  </Button>
                  <Button variant="destructive" disabled={actionsDisabled} onClick={() => setWithdrawing(submission)}>
                    {t("skills.submissions.withdraw")}
                  </Button>
                </div>
              )}
              {canReview && (
                <SkillScanPanel
                  id={id}
                  accessToken={accessToken}
                  queryScope={queryScope}
                  pending={submission.status === "pending_review"}
                />
              )}
              {canDecide && (
                <>
                  <label htmlFor="skill-approval-visibility" className="text-sm font-medium">
                    {t("skills.submissions.approvalVisibility")}
                  </label>
                  <select
                    id="skill-approval-visibility"
                    value={finalVisibility}
                    onChange={(event) => setApprovalVisibility(event.target.value as "public" | "private")}
                    disabled={busy}
                    className="border-input bg-background rounded-md border px-3 py-2 text-sm"
                  >
                    <option value="public">{t("skills.submissions.public")}</option>
                    <option value="private">{t("skills.submissions.private")}</option>
                  </select>
                  <label htmlFor="skill-rejection-reason" className="text-sm font-medium">
                    {t("skills.submissions.reasonLabel")}
                  </label>
                  <Controller
                    control={control}
                    name="reason"
                    render={({ field }) => (
                      <Textarea
                        id="skill-rejection-reason"
                        value={field.value}
                        maxLength={2000}
                        onChange={(event) => field.onChange(event.target.value)}
                        disabled={busy}
                      />
                    )}
                  />
                  <div className="flex justify-end gap-2">
                    <Button variant="destructive" onClick={() => void review("reject")} disabled={actionsDisabled}>
                      {t("skills.submissions.reject")}
                    </Button>
                    <Button onClick={() => void review("approve")} disabled={actionsDisabled}>
                      {t("skills.submissions.approve")}
                    </Button>
                  </div>
                </>
              )}
            </>
          )}
          {error && (
            <p role="alert" className="text-sm text-destructive">
              {error}
            </p>
          )}
        </DialogContent>
      </Dialog>
      {editing && (
        <AddPluginForm
          key={`${editing.id}-${editing.revision}`}
          visible
          accessToken={accessToken}
          skill={{ ...editing.proposal, id: editing.id, visibility: "private", security_scan_passed: false }}
          submission={{
            value: editing,
            publishedVersion: current?.version ?? null,
            onChanged: () => {
              void onChanged();
            },
          }}
          onClose={() => setEditing(null)}
          requiresApproval
        />
      )}
      <AlertDialog open={Boolean(withdrawing)} onOpenChange={(open) => !open && !busy && setWithdrawing(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t("skills.submissions.withdraw")}</AlertDialogTitle>
            <AlertDialogDescription>{t("skills.submissions.withdrawNotice")}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={busy}>{t("skills.addForm.cancel")}</AlertDialogCancel>
            <Button variant="destructive" disabled={busy} onClick={() => void withdraw()}>
              {t("skills.submissions.confirmWithdraw")}
            </Button>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
}

interface SkillSubmissionsProps {
  userRole: string;
  isViewOnly: boolean;
  accessToken: string;
  queryScope: QueryKey;
  canReview: boolean;
  canWrite: boolean;
  adminView: boolean;
  onChanged: () => Promise<void>;
}

export default function SkillSubmissions({
  userRole,
  isViewOnly,
  accessToken,
  queryScope,
  canReview,
  canWrite,
  adminView,
  onChanged,
}: SkillSubmissionsProps) {
  const { t, i18n: locale } = useTranslation();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const { pagination, onPaginationChange } = useUrlTableState(SUBMISSION_TABLE_STATE);
  const { pageIndex, pageSize } = pagination;
  const submissions = useQuery({
    queryKey: [...queryScope, "submissions", pageIndex, pageSize],
    queryFn: () => listSkillSubmissions(accessToken, { limit: pageSize, offset: pageIndex * pageSize }),
  });
  const users = useUserIdentityLookup(
    submissions.data?.submissions.flatMap((submission) => [submission.submitted_by, submission.reviewed_by]) ?? [],
    { accessToken, userRole, isViewOnly },
  );
  const isEmpty = submissions.isSuccess && submissions.data.submissions.length === 0;
  const changePage = (page: number) => {
    setSelectedId(null);
    onPaginationChange({ pageIndex: page, pageSize });
  };
  return (
    <div className="space-y-4 py-4">
      <p className="text-sm text-muted-foreground">
        {t(adminView ? "skills.submissions.adminIntro" : "skills.submissions.authorIntro")}
      </p>
      {submissions.isPending && <p>{t("skills.submissions.loading")}</p>}
      {submissions.isError && (
        <div role="alert" className="text-sm text-destructive">
          {t("skills.submissions.loadFailed")}
          <Button variant="link" onClick={() => void submissions.refetch()}>
            {t("skills.submissions.retry")}
          </Button>
        </div>
      )}
      {isEmpty && (
        <p className="py-8 text-center text-sm text-muted-foreground">
          {t(pageIndex === 0 ? "skills.submissions.empty" : "skills.submissions.emptyPage")}
        </p>
      )}
      {submissions.data?.submissions.map((submission) => (
        <div key={submission.id} className="rounded-lg border bg-card p-4">
          <div className="flex items-start justify-between gap-4">
            <div className="min-w-0 space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="break-all text-sm font-semibold">{submission.skill_name}</h2>
                <SubmissionStatus status={submission.status} />
                <span className="text-xs text-muted-foreground">
                  {t(`skills.submissions.operation.${submission.operation}`)}
                </span>
              </div>
              <p className="text-sm text-muted-foreground">{submission.proposal.description}</p>
              <p className="text-xs text-muted-foreground" title={submission.submitted_by}>
                {t("skills.submissions.submittedBy", { name: userIdentityLabel(submission.submitted_by, users) })} ·{" "}
                {displayTimestamp(new Date(submission.created_at), locale.language)}
              </p>
              {submission.rejection_reason && (
                <p className="text-sm text-destructive">
                  {t("skills.submissions.rejectionReason", { reason: submission.rejection_reason })}
                </p>
              )}
            </div>
            <Button variant="outline" size="sm" onClick={() => setSelectedId(submission.id)}>
              {t(
                canReview && submission.status === "pending_review"
                  ? "skills.submissions.review"
                  : "skills.submissions.details",
              )}
            </Button>
          </div>
        </div>
      ))}
      <div className="flex items-center justify-end gap-3">
        <span className="text-sm text-muted-foreground">{t("skills.submissions.page", { page: pageIndex + 1 })}</span>
        <Button
          variant="outline"
          disabled={pageIndex === 0 || submissions.isFetching}
          onClick={() => changePage(pageIndex - 1)}
        >
          {t("skills.submissions.previous")}
        </Button>
        <Button
          variant="outline"
          disabled={!submissions.data?.has_more || submissions.isFetching || submissions.isError}
          onClick={() => changePage(pageIndex + 1)}
        >
          {t("skills.submissions.next")}
        </Button>
      </div>
      {selectedId && (
        <SubmissionReview
          userRole={userRole}
          isViewOnly={isViewOnly}
          key={selectedId}
          id={selectedId}
          accessToken={accessToken}
          queryScope={queryScope}
          canReview={canReview}
          canWrite={canWrite}
          onClose={() => setSelectedId(null)}
          onChanged={onChanged}
        />
      )}
    </div>
  );
}
