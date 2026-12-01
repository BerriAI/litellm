import { KeyRound } from "lucide-react";
import { useId, useState } from "react";
import { CopyToClipboard } from "react-copy-to-clipboard";
import { useTranslation } from "react-i18next";
import {
  useBulkGenerateTeamKeys,
  type BulkGenerateTeamKeysResponse,
} from "@/app/(dashboard)/hooks/teams/useBulkGenerateTeamKeys";
import { parseErrorMessage } from "@/components/shared/errorUtils";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field, FieldDescription, FieldError, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { codeSamples } from "@/i18n/untranslated/codeSamples";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { toast } from "@/lib/toast";
import type { Member } from "@/components/networking";
import {
  buildBulkGenerateKeysRequest,
  buildCreatedKeysCsv,
  downloadCreatedKeysCsv,
  EMPTY_BULK_GENERATE_KEYS_FORM,
  keysNotEmailed,
  memberIdsWithoutEmail,
  validateBulkGenerateKeysForm,
  type BulkGenerateKeysFormValues,
} from "./bulkGenerateTeamKeys";

interface BulkGenerateKeysButtonProps {
  teamId: string;
  members: Member[];
  canEdit: boolean;
  onKeysCreated: () => void;
}

export function BulkGenerateKeysButton({ teamId, members, canEdit, onKeysCreated }: BulkGenerateKeysButtonProps) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  if (!canEdit) return null;
  return (
    <div className="mb-4 flex justify-end">
      <Button variant="outline" onClick={() => setOpen(true)}>
        <KeyRound className="size-4" />
        {t("teams.bulkGenerateKeys.open")}
      </Button>
      <BulkGenerateKeysDialog
        teamId={teamId}
        members={members}
        open={open}
        onClose={() => setOpen(false)}
        onKeysCreated={onKeysCreated}
      />
    </div>
  );
}

interface BulkGenerateKeysDialogProps {
  teamId: string;
  members: Member[];
  open: boolean;
  onClose: () => void;
  onKeysCreated: () => void;
}

const EMAIL_STATUS_KEYS = {
  sent: "teams.bulkGenerateKeys.results.emailStatus.sent",
  not_sent: "teams.bulkGenerateKeys.results.emailStatus.notSent",
  not_requested: "teams.bulkGenerateKeys.results.emailStatus.notRequested",
} as const;

export default function BulkGenerateKeysDialog({
  teamId,
  members,
  open,
  onClose,
  onKeysCreated,
}: BulkGenerateKeysDialogProps) {
  const { t } = useTranslation();
  const fieldId = useId();
  const [values, setValues] = useState<BulkGenerateKeysFormValues>(EMPTY_BULK_GENERATE_KEYS_FORM);
  const [result, setResult] = useState<BulkGenerateTeamKeysResponse | null>(null);
  const { mutate, isPending } = useBulkGenerateTeamKeys();
  const errors = validateBulkGenerateKeysForm(values);
  const withoutEmail = memberIdsWithoutEmail(members);
  const notEmailed = result === null ? [] : keysNotEmailed(result.created_keys);

  const setValue = <K extends keyof BulkGenerateKeysFormValues>(key: K, value: BulkGenerateKeysFormValues[K]) =>
    setValues((current) => ({ ...current, [key]: value }));

  const close = () => {
    setValues(EMPTY_BULK_GENERATE_KEYS_FORM);
    setResult(null);
    onClose();
  };

  const submit = () =>
    mutate(buildBulkGenerateKeysRequest(teamId, values), {
      onSuccess: (response) => {
        setResult(response);
        if (response.created_keys.length > 0) onKeysCreated();
      },
      onError: (error) => toast.fromError(parseErrorMessage(error)),
    });

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen && !isPending) close();
      }}
    >
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>{t("teams.bulkGenerateKeys.title")}</DialogTitle>
        </DialogHeader>
        {result === null ? (
          <>
            <p className="text-sm text-muted-foreground">{t("teams.bulkGenerateKeys.description")}</p>
            <div className="flex flex-col gap-4">
              <Field data-invalid={errors.includes("aliasNeedsUserId")}>
                <FieldLabel htmlFor={`${fieldId}-alias`}>{t("teams.bulkGenerateKeys.fields.alias.label")}</FieldLabel>
                <Input
                  id={`${fieldId}-alias`}
                  value={values.keyAliasTemplate}
                  placeholder={codeSamples.bulkGenerateKeys.aliasPattern}
                  onChange={(event) => setValue("keyAliasTemplate", event.target.value)}
                />
                <FieldDescription>{t("teams.bulkGenerateKeys.fields.alias.description")}</FieldDescription>
                {errors.includes("aliasNeedsUserId") && (
                  <FieldError>{t("teams.bulkGenerateKeys.fields.alias.needsUserId")}</FieldError>
                )}
              </Field>
              <Field>
                <FieldLabel htmlFor={`${fieldId}-duration`}>
                  {t("teams.bulkGenerateKeys.fields.duration.label")}
                </FieldLabel>
                <Input
                  id={`${fieldId}-duration`}
                  value={values.duration}
                  placeholder={codeSamples.bulkGenerateKeys.duration}
                  onChange={(event) => setValue("duration", event.target.value)}
                />
                <FieldDescription>{t("teams.bulkGenerateKeys.fields.duration.description")}</FieldDescription>
              </Field>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <Field data-invalid={errors.includes("invalidBudget")}>
                  <FieldLabel htmlFor={`${fieldId}-budget`}>
                    {t("teams.bulkGenerateKeys.fields.maxBudget.label")}
                  </FieldLabel>
                  <Input
                    id={`${fieldId}-budget`}
                    inputMode="decimal"
                    value={values.maxBudget}
                    onChange={(event) => setValue("maxBudget", event.target.value)}
                  />
                  {errors.includes("invalidBudget") && (
                    <FieldError>{t("teams.bulkGenerateKeys.fields.maxBudget.invalid")}</FieldError>
                  )}
                </Field>
                <Field data-invalid={errors.includes("invalidTpm")}>
                  <FieldLabel htmlFor={`${fieldId}-tpm`}>
                    {t("teams.bulkGenerateKeys.fields.tpmLimit.label")}
                  </FieldLabel>
                  <Input
                    id={`${fieldId}-tpm`}
                    inputMode="numeric"
                    value={values.tpmLimit}
                    onChange={(event) => setValue("tpmLimit", event.target.value)}
                  />
                  {errors.includes("invalidTpm") && (
                    <FieldError>{t("teams.bulkGenerateKeys.fields.wholeNumber")}</FieldError>
                  )}
                </Field>
                <Field data-invalid={errors.includes("invalidRpm")}>
                  <FieldLabel htmlFor={`${fieldId}-rpm`}>
                    {t("teams.bulkGenerateKeys.fields.rpmLimit.label")}
                  </FieldLabel>
                  <Input
                    id={`${fieldId}-rpm`}
                    inputMode="numeric"
                    value={values.rpmLimit}
                    onChange={(event) => setValue("rpmLimit", event.target.value)}
                  />
                  {errors.includes("invalidRpm") && (
                    <FieldError>{t("teams.bulkGenerateKeys.fields.wholeNumber")}</FieldError>
                  )}
                </Field>
              </div>
              <Field orientation="horizontal">
                <Checkbox
                  id={`${fieldId}-email`}
                  checked={values.sendInviteEmail}
                  onCheckedChange={(checked) => setValue("sendInviteEmail", checked === true)}
                />
                <FieldLabel htmlFor={`${fieldId}-email`}>
                  {t("teams.bulkGenerateKeys.fields.sendEmail.label")}
                </FieldLabel>
              </Field>
              {values.sendInviteEmail && withoutEmail.length > 0 && (
                <Alert>
                  <AlertTitle>
                    {t("teams.bulkGenerateKeys.fields.sendEmail.noEmailTitle", { count: withoutEmail.length })}
                  </AlertTitle>
                  <AlertDescription>
                    <p>{t("teams.bulkGenerateKeys.fields.sendEmail.noEmailDescription")}</p>
                    <p className="font-mono text-xs">{withoutEmail.join(", ")}</p>
                  </AlertDescription>
                </Alert>
              )}
            </div>
            <DialogFooter>
              <Button variant="outline" onClick={close} disabled={isPending}>
                {t("teams.bulkGenerateKeys.cancel")}
              </Button>
              <Button onClick={submit} disabled={isPending || errors.length > 0}>
                {isPending ? t("teams.bulkGenerateKeys.creating") : t("teams.bulkGenerateKeys.create")}
              </Button>
            </DialogFooter>
          </>
        ) : (
          <>
            <p className="text-sm">
              {t("teams.bulkGenerateKeys.results.summary", {
                created: result.created_keys.length,
                skipped: result.skipped_members.length,
                failed: result.failed_members.length,
              })}
            </p>
            {result.created_keys.length > 0 && (
              <>
                <Alert>
                  <AlertTitle>{t("teams.bulkGenerateKeys.results.saveNow.title")}</AlertTitle>
                  <AlertDescription>{t("teams.bulkGenerateKeys.results.saveNow.description")}</AlertDescription>
                </Alert>
                <div className="max-h-64 overflow-auto rounded-md border">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>{t("teams.bulkGenerateKeys.results.columns.member")}</TableHead>
                        <TableHead>{t("teams.bulkGenerateKeys.results.columns.key")}</TableHead>
                        <TableHead>{t("teams.bulkGenerateKeys.results.columns.email")}</TableHead>
                        <TableHead />
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {result.created_keys.map((created) => (
                        <TableRow key={created.user_id}>
                          <TableCell>{created.user_id}</TableCell>
                          <TableCell className="font-mono text-xs">{created.key}</TableCell>
                          <TableCell title={created.email_not_sent_reason ?? undefined}>
                            {t(EMAIL_STATUS_KEYS[created.email_status])}
                            {created.email_not_sent_reason && (
                              <span className="block text-xs text-muted-foreground">
                                {created.email_not_sent_reason}
                              </span>
                            )}
                          </TableCell>
                          <TableCell>
                            <CopyToClipboard
                              text={created.key}
                              onCopy={() => toast.success(t("teams.bulkGenerateKeys.results.keyCopied"))}
                            >
                              <Button variant="outline" size="sm">
                                {t("teams.bulkGenerateKeys.results.copyKey", { member: created.user_id })}
                              </Button>
                            </CopyToClipboard>
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              </>
            )}
            {notEmailed.length > 0 && (
              <Alert variant="destructive">
                <AlertTitle>
                  {t("teams.bulkGenerateKeys.results.notEmailedTitle", { count: notEmailed.length })}
                </AlertTitle>
                <AlertDescription>
                  <p>{t("teams.bulkGenerateKeys.results.notEmailedDescription")}</p>
                  <p className="font-mono text-xs">{notEmailed.map((created) => created.user_id).join(", ")}</p>
                </AlertDescription>
              </Alert>
            )}
            {result.failed_members.length > 0 && (
              <Alert variant="destructive">
                <AlertTitle>{t("teams.bulkGenerateKeys.results.failedTitle")}</AlertTitle>
                <AlertDescription>
                  <ul className="list-disc pl-4">
                    {result.failed_members.map((failed) => (
                      <li key={failed.user_id ?? failed.user_email}>
                        {failed.user_id ?? failed.user_email}: {failed.failed_reason}
                      </li>
                    ))}
                  </ul>
                </AlertDescription>
              </Alert>
            )}
            {result.members_remaining > 0 && (
              <p className="text-sm text-muted-foreground">
                {t("teams.bulkGenerateKeys.results.remaining", { count: result.members_remaining })}
              </p>
            )}
            <DialogFooter>
              {result.created_keys.length > 0 && (
                <Button
                  variant="outline"
                  onClick={() => downloadCreatedKeysCsv(teamId, buildCreatedKeysCsv(result.created_keys))}
                >
                  {t("teams.bulkGenerateKeys.results.downloadCsv")}
                </Button>
              )}
              <Button onClick={close}>{t("teams.bulkGenerateKeys.results.done")}</Button>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
