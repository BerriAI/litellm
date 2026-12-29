import { UserPlus } from "lucide-react";
import { useId, useState, type ChangeEvent } from "react";
import { useController } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { useBulkAddTeamMembers } from "@/app/(dashboard)/hooks/teams/useBulkAddTeamMembers";
import type { Member } from "@/components/networking";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field, FieldDescription, FieldError, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Textarea } from "@/components/ui/textarea";
import { useZodForm } from "@/lib/forms/useZodForm";
import { mapBulkAddMembersInput } from "./bulk-add-members-form/mapper";
import { bulkAddMembersSchema, emptyBulkAddMembersForm } from "./bulk-add-members-form/schema";
import { BULK_ADD_MEMBERS_LIMIT, parseMemberList, type AddedOutcome, type MemberRole } from "./bulkAddTeamMembers";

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

interface BulkAddMembersDialogBodyProps {
  teamId: string;
  members: Member[];
  isPending: boolean;
  mutate: ReturnType<typeof useBulkAddTeamMembers>["mutate"];
  onClose: () => void;
  onMembersAdded: () => void;
}

function BulkAddMembersDialogBody({
  teamId,
  members,
  isPending,
  mutate,
  onClose,
  onMembersAdded,
}: BulkAddMembersDialogBodyProps) {
  const { t } = useTranslation();
  const fieldId = useId();
  const form = useZodForm(bulkAddMembersSchema, { defaultValues: emptyBulkAddMembersForm });
  const { field: textField } = useController({ control: form.control, name: "text" });
  const { field: roleField } = useController({ control: form.control, name: "role" });
  const { field: budgetField } = useController({ control: form.control, name: "budget" });
  const [outcomes, setOutcomes] = useState<readonly AddedOutcome[] | null>(null);
  const [processed, setProcessed] = useState(0);
  const existingEmails = members.flatMap((member) => (member.user_email ? [member.user_email] : []));
  const { emails, skipped } = parseMemberList(textField.value, existingEmails);
  const overLimit = emails.length > BULK_ADD_MEMBERS_LIMIT;
  const budgetValid = bulkAddMembersSchema.shape.budget.safeParse(budgetField.value).success;
  const canSubmit = emails.length > 0 && !overLimit && budgetValid;
  const roleLabels = { user: t("teams.bulkAddMembers.roles.user"), admin: t("teams.bulkAddMembers.roles.admin") };

  const loadFile = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => textField.onChange(String(reader.result ?? ""));
    reader.readAsText(file);
  };

  const showOutcomes = (result: readonly AddedOutcome[]) => {
    setOutcomes(result);
    if (!result.every(isFailed)) onMembersAdded();
  };

  const submit = () => {
    setProcessed(0);
    const input = mapBulkAddMembersInput(teamId, emails, form.getValues(), setProcessed);
    mutate(input, { onSuccess: showOutcomes });
  };

  if (outcomes !== null) {
    return <SubmissionResult outcomes={outcomes} onBack={() => setOutcomes(null)} onClose={onClose} />;
  }

  return (
    <>
      <p className="text-sm text-muted-foreground">{t("teams.bulkAddMembers.description")}</p>
      <div className="flex flex-col gap-4">
        <Field data-invalid={overLimit}>
          <FieldLabel htmlFor={`${fieldId}-emails`}>{t("teams.bulkAddMembers.fields.emails.label")}</FieldLabel>
          <Textarea
            id={`${fieldId}-emails`}
            className="max-h-48 font-mono text-xs"
            rows={6}
            value={textField.value}
            onChange={(event) => textField.onChange(event.target.value)}
          />
          <FieldDescription>{t("teams.bulkAddMembers.fields.emails.description")}</FieldDescription>
          {overLimit && (
            <FieldError>{t("teams.bulkAddMembers.overLimit", { limit: BULK_ADD_MEMBERS_LIMIT })}</FieldError>
          )}
        </Field>
        <Field>
          <FieldLabel htmlFor={`${fieldId}-file`}>{t("teams.bulkAddMembers.fields.file.label")}</FieldLabel>
          <Input id={`${fieldId}-file`} type="file" accept=".csv,.txt,text/csv,text/plain" onChange={loadFile} />
        </Field>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <Field>
            <FieldLabel htmlFor={`${fieldId}-role`}>{t("teams.bulkAddMembers.fields.role.label")}</FieldLabel>
            <Select
              items={roleLabels}
              value={roleField.value}
              onValueChange={(role: MemberRole | null) => roleField.onChange(role ?? emptyBulkAddMembersForm.role)}
            >
              <SelectTrigger id={`${fieldId}-role`} className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="user">{roleLabels.user}</SelectItem>
                <SelectItem value="admin">{roleLabels.admin}</SelectItem>
              </SelectContent>
            </Select>
          </Field>
          <Field data-invalid={!budgetValid}>
            <FieldLabel htmlFor={`${fieldId}-budget`}>{t("teams.bulkAddMembers.fields.budget.label")}</FieldLabel>
            <Input
              id={`${fieldId}-budget`}
              inputMode="decimal"
              value={budgetField.value}
              onChange={(event) => budgetField.onChange(event.target.value)}
            />
            <FieldDescription>{t("teams.bulkAddMembers.fields.budget.description")}</FieldDescription>
            {!budgetValid && <FieldError>{t("teams.bulkAddMembers.fields.budget.invalid")}</FieldError>}
          </Field>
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
      </div>
      <DialogFooter>
        <Button variant="outline" onClick={onClose} disabled={isPending}>
          {t("teams.bulkAddMembers.cancel")}
        </Button>
        <Button onClick={submit} disabled={isPending || !canSubmit}>
          {isPending
            ? t("teams.bulkAddMembers.adding", { processed, total: emails.length })
            : t("teams.bulkAddMembers.add", { count: emails.length })}
        </Button>
      </DialogFooter>
    </>
  );
}

export default function BulkAddMembersDialog({
  teamId,
  members,
  open,
  onClose,
  onMembersAdded,
}: BulkAddMembersDialogProps) {
  const { t } = useTranslation();
  const { mutate, isPending } = useBulkAddTeamMembers();
  const [resetKey, setResetKey] = useState(0);

  const close = () => {
    setResetKey((current) => current + 1);
    onClose();
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen && !isPending) close();
      }}
    >
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>{t("teams.bulkAddMembers.title")}</DialogTitle>
        </DialogHeader>
        <BulkAddMembersDialogBody
          key={resetKey}
          teamId={teamId}
          members={members}
          isPending={isPending}
          mutate={mutate}
          onClose={close}
          onMembersAdded={onMembersAdded}
        />
      </DialogContent>
    </Dialog>
  );
}
