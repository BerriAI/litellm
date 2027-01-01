import { UserPlus } from "lucide-react";
import { useId, useMemo, useState, type ChangeEvent } from "react";
import { useWatch } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { useBulkAddTeamMembers } from "@/app/(dashboard)/hooks/teams/useBulkAddTeamMembers";
import type { Member } from "@/components/networking";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { DialogFooter } from "@/components/ui/dialog";
import { Field, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Textarea } from "@/components/ui/textarea";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { mapBulkAddMembersInput } from "./bulk-add-members-form/mapper";
import {
  buildBulkAddMembersSchema,
  emptyBulkAddMembersForm,
  type BulkAddMembersFormValues,
} from "./bulk-add-members-form/schema";
import { parseMemberList, type AddedOutcome, type MemberRole } from "./bulkAddTeamMembers";

interface BulkAddMembersProps {
  canEdit: boolean;
  teamId: string;
  members: Member[];
  onMembersAdded: () => void;
}

type FailedOutcome = Extract<AddedOutcome, { status: "failed" }>;

const SKIP_REASON_KEYS = {
  invalid: "teams.bulkAddMembers.skipReason.invalid",
  duplicate: "teams.bulkAddMembers.skipReason.duplicate",
  existing: "teams.bulkAddMembers.skipReason.existing",
} as const;

const OUTCOME_KEYS = {
  added: "teams.bulkAddMembers.results.added",
  existing: "teams.bulkAddMembers.results.existing",
  failed: "teams.bulkAddMembers.results.failed",
} as const;

const BULK_ADD_MEMBERS_SERVER_FIELD_MAP: Record<string, keyof BulkAddMembersFormValues> = {
  member: "text",
  members: "text",
  role: "role",
  max_budget_in_team: "budget",
};

const isFailed = (outcome: AddedOutcome): outcome is FailedOutcome => outcome.status === "failed";

export function BulkAddMembersButton(props: BulkAddMembersProps) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  if (!props.canEdit) return null;
  return (
    <>
      <Button variant="outline" onClick={() => setOpen(true)}>
        <UserPlus className="size-4" />
        {t("teams.bulkAddMembers.open")}
      </Button>
      <BulkAddMembersDialog
        teamId={props.teamId}
        members={props.members}
        onMembersAdded={props.onMembersAdded}
        open={open}
        onClose={() => setOpen(false)}
      />
    </>
  );
}

interface SubmissionResultProps {
  outcomes: readonly AddedOutcome[];
  onBack: () => void;
  onClose: () => void;
}

function SubmissionResult({ outcomes, onBack, onClose }: SubmissionResultProps) {
  const { t } = useTranslation();
  const failed = outcomes.filter(isFailed);
  const reasons = [...new Set(failed.map((outcome) => outcome.error))];
  return (
    <>
      <p className="text-sm">
        {t("teams.bulkAddMembers.results.summary", {
          added: outcomes.filter((outcome) => outcome.status === "added").length,
          existing: outcomes.filter((outcome) => outcome.status === "existing").length,
        })}
      </p>
      {failed.length > 0 && (
        <Alert variant="destructive">
          <AlertTitle>{t("teams.bulkAddMembers.results.failedTitle", { count: failed.length })}</AlertTitle>
          <AlertDescription>
            {reasons.map((reason) => (
              <p key={reason}>{reason}</p>
            ))}
            <p>{t("teams.bulkAddMembers.results.failedDescription")}</p>
          </AlertDescription>
        </Alert>
      )}
      <div className="max-h-64 overflow-auto rounded-md border">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>{t("teams.bulkAddMembers.results.columns.email")}</TableHead>
              <TableHead>{t("teams.bulkAddMembers.results.columns.result")}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {outcomes.map((outcome) => (
              <TableRow key={outcome.email}>
                <TableCell>{outcome.email}</TableCell>
                <TableCell>{t(OUTCOME_KEYS[outcome.status])}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
      <DialogFooter>
        {failed.length > 0 && (
          <Button variant="outline" onClick={onBack}>
            {t("teams.bulkAddMembers.results.back")}
          </Button>
        )}
        <Button onClick={onClose}>{t("teams.bulkAddMembers.results.done")}</Button>
      </DialogFooter>
    </>
  );
}

interface BulkAddMembersDialogProps extends Omit<BulkAddMembersProps, "canEdit"> {
  open: boolean;
  onClose: () => void;
}

export default function BulkAddMembersDialog({
  teamId,
  members,
  open,
  onClose,
  onMembersAdded,
}: BulkAddMembersDialogProps) {
  const { t } = useTranslation();
  const fileInputId = useId();
  const { mutateAsync } = useBulkAddTeamMembers();
  const [outcomes, setOutcomes] = useState<readonly AddedOutcome[] | null>(null);
  const [processed, setProcessed] = useState(0);
  const [fileInputKey, setFileInputKey] = useState(0);

  const existingEmails = useMemo(
    () => members.flatMap((member) => (member.user_email ? [member.user_email] : [])),
    [members],
  );
  const schema = useMemo(() => buildBulkAddMembersSchema(existingEmails, t), [existingEmails, t]);
  const form = useZodForm(schema, {
    defaultValues: emptyBulkAddMembersForm,
    mode: "onTouched",
  });

  const textValue = useWatch({ control: form.control, name: "text" }) ?? "";
  const { emails, skipped } = useMemo(
    () => parseMemberList(textValue, existingEmails),
    [textValue, existingEmails],
  );
  const roleLabels = {
    user: t("teams.bulkAddMembers.roles.user"),
    admin: t("teams.bulkAddMembers.roles.admin"),
  };

  const resetDialog = () => {
    form.reset(emptyBulkAddMembersForm);
    setOutcomes(null);
    setProcessed(0);
    setFileInputKey((current) => current + 1);
  };

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (values) => {
    form.clearErrors("root.serverError");
    setProcessed(0);
    const { emails: parsedEmails } = parseMemberList(values.text, existingEmails);
    try {
      const input = mapBulkAddMembersInput(teamId, parsedEmails, values, setProcessed);
      const result = await mutateAsync(input);
      setOutcomes(result);
      if (!result.every(isFailed)) onMembersAdded();
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: BULK_ADD_MEMBERS_SERVER_FIELD_MAP,
        fallbackMessage: t("teams.bulkAddMembers.failed"),
      });
    }
  });

  const loadFile = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      form.setValue("text", String(reader.result ?? ""), {
        shouldDirty: true,
        shouldTouch: true,
        shouldValidate: true,
      });
    };
    reader.readAsText(file);
  };

  const handleClose = () => {
    if (isSubmitting) return;
    resetDialog();
    onClose();
  };

  return (
    <FormDialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) onClose();
      }}
      onReset={resetDialog}
      isSubmitting={isSubmitting}
      title={t("teams.bulkAddMembers.title")}
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-2xl"
    >
      {outcomes !== null ? (
        <SubmissionResult outcomes={outcomes} onBack={() => setOutcomes(null)} onClose={handleClose} />
      ) : (
        <form onSubmit={onSubmit} noValidate className="flex flex-col gap-4">
          <p className="text-sm text-muted-foreground">{t("teams.bulkAddMembers.description")}</p>
          <FormField
            control={form.control}
            name="text"
            label={t("teams.bulkAddMembers.fields.emails.label")}
            description={t("teams.bulkAddMembers.fields.emails.description")}
            required
          >
            {({ ref, value, onChange, onBlur, id, ...rest }) => (
              <Textarea
                ref={ref}
                id={id}
                {...rest}
                className="max-h-48 font-mono text-xs"
                rows={6}
                value={value}
                onChange={(event) => onChange(event.target.value)}
                onBlur={onBlur}
                disabled={isSubmitting}
              />
            )}
          </FormField>
          <Field>
            <FieldLabel htmlFor={fileInputId}>{t("teams.bulkAddMembers.fields.file.label")}</FieldLabel>
            <Input
              key={fileInputKey}
              id={fileInputId}
              type="file"
              accept=".csv,.txt,text/csv,text/plain"
              onChange={loadFile}
              disabled={isSubmitting}
            />
          </Field>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <FormField
              control={form.control}
              name="role"
              label={t("teams.bulkAddMembers.fields.role.label")}
            >
              {({ ref, value, onChange, onBlur, id, ...rest }) => (
                <Select
                  items={roleLabels}
                  value={value}
                  onValueChange={(role: MemberRole | null) => onChange(role ?? emptyBulkAddMembersForm.role)}
                  disabled={isSubmitting}
                >
                  <SelectTrigger ref={ref} id={id} onBlur={onBlur} {...rest} className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="user">{roleLabels.user}</SelectItem>
                    <SelectItem value="admin">{roleLabels.admin}</SelectItem>
                  </SelectContent>
                </Select>
              )}
            </FormField>
            <FormField
              control={form.control}
              name="budget"
              label={t("teams.bulkAddMembers.fields.budget.label")}
              description={t("teams.bulkAddMembers.fields.budget.description")}
            >
              {({ ref, value, onChange, onBlur, id, ...rest }) => (
                <Input
                  ref={ref}
                  id={id}
                  {...rest}
                  inputMode="decimal"
                  value={value}
                  onChange={(event) => onChange(event.target.value)}
                  onBlur={onBlur}
                  disabled={isSubmitting}
                />
              )}
            </FormField>
          </div>
          <p role="status" className="text-sm">
            {t("teams.bulkAddMembers.preview", { count: emails.length })}
          </p>
          {skipped.length > 0 && (
            <Alert>
              <AlertTitle>{t("teams.bulkAddMembers.skippedTitle", { count: skipped.length })}</AlertTitle>
              <AlertDescription>
                <ul className="max-h-32 list-disc overflow-auto pl-4">
                  {skipped.map((entry, index) => (
                    <li key={`${entry.value}-${index}`}>
                      <span className="font-mono text-xs">{entry.value}</span>: {t(SKIP_REASON_KEYS[entry.reason])}
                    </li>
                  ))}
                </ul>
              </AlertDescription>
            </Alert>
          )}
          <FormErrorAlert message={form.formState.errors.root?.serverError?.message} />
          <FormFooter
            isSubmitting={isSubmitting}
            cancelLabel={t("teams.bulkAddMembers.cancel")}
            onCancel={handleClose}
            submitLabel={t("teams.bulkAddMembers.add", { count: emails.length })}
            submittingLabel={t("teams.bulkAddMembers.adding", { processed, total: emails.length })}
          />
        </form>
      )}
    </FormDialog>
  );
}
