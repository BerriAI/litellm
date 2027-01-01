import { KeyRound } from "lucide-react";
import { useMemo, useState } from "react";
import { CopyToClipboard } from "react-copy-to-clipboard";
import { useWatch } from "react-hook-form";
import { useTranslation } from "react-i18next";
import {
  useBulkGenerateTeamKeys,
  type BulkGenerateTeamKeysResponse,
} from "@/app/(dashboard)/hooks/teams/useBulkGenerateTeamKeys";
import type { Member } from "@/components/networking";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { DialogFooter } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { codeSamples } from "@/i18n/untranslated/codeSamples";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toast } from "@/lib/toast";
import { mapBulkGenerateKeysRequest } from "./bulk-generate-keys-form/mapper";
import { buildBulkGenerateKeysSchema, emptyBulkGenerateKeysForm } from "./bulk-generate-keys-form/schema";
import {
  buildCreatedKeysCsv,
  downloadCreatedKeysCsv,
  keysNotEmailed,
  memberIdsWithoutEmail,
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
    <>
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
    </>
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

const BULK_GENERATE_KEYS_SERVER_FIELD_MAP: Record<string, keyof BulkGenerateKeysFormValues> = {
  key_alias_template: "keyAliasTemplate",
  duration: "duration",
  "key_fields.duration": "duration",
  max_budget: "maxBudget",
  "key_fields.max_budget": "maxBudget",
  tpm_limit: "tpmLimit",
  "key_fields.tpm_limit": "tpmLimit",
  rpm_limit: "rpmLimit",
  "key_fields.rpm_limit": "rpmLimit",
  send_invite_email: "sendInviteEmail",
};

export default function BulkGenerateKeysDialog({
  teamId,
  members,
  open,
  onClose,
  onKeysCreated,
}: BulkGenerateKeysDialogProps) {
  const { t } = useTranslation();
  const schema = useMemo(() => buildBulkGenerateKeysSchema(t), [t]);
  const form = useZodForm(schema, {
    defaultValues: emptyBulkGenerateKeysForm,
    mode: "onTouched",
  });
  const sendInviteEmail = useWatch({ control: form.control, name: "sendInviteEmail" });
  const [result, setResult] = useState<BulkGenerateTeamKeysResponse | null>(null);
  const { mutateAsync } = useBulkGenerateTeamKeys();
  const withoutEmail = useMemo(() => memberIdsWithoutEmail(members), [members]);
  const notEmailed = result === null ? [] : keysNotEmailed(result.created_keys);

  const resetDialog = () => {
    form.reset(emptyBulkGenerateKeysForm);
    setResult(null);
  };

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (values) => {
    form.clearErrors("root.serverError");
    try {
      const response = await mutateAsync(mapBulkGenerateKeysRequest(teamId, values));
      setResult(response);
      if (response.created_keys.length > 0) onKeysCreated();
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: BULK_GENERATE_KEYS_SERVER_FIELD_MAP,
        fallbackMessage: t("teams.bulkGenerateKeys.failed"),
      });
    }
  });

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
      title={t("teams.bulkGenerateKeys.title")}
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-3xl"
    >
      {result === null ? (
        <form onSubmit={onSubmit} noValidate className="flex flex-col gap-4">
          <p className="text-sm text-muted-foreground">{t("teams.bulkGenerateKeys.description")}</p>
          <FormField
            control={form.control}
            name="keyAliasTemplate"
            label={t("teams.bulkGenerateKeys.fields.alias.label")}
            description={t("teams.bulkGenerateKeys.fields.alias.description")}
          >
            {({ ref, value, onChange, onBlur, id, ...rest }) => (
              <Input
                ref={ref}
                id={id}
                {...rest}
                value={value}
                placeholder={codeSamples.bulkGenerateKeys.aliasPattern}
                onChange={(event) => onChange(event.target.value)}
                onBlur={onBlur}
                disabled={isSubmitting}
              />
            )}
          </FormField>
          <FormField
            control={form.control}
            name="duration"
            label={t("teams.bulkGenerateKeys.fields.duration.label")}
            description={t("teams.bulkGenerateKeys.fields.duration.description")}
          >
            {({ ref, value, onChange, onBlur, id, ...rest }) => (
              <Input
                ref={ref}
                id={id}
                {...rest}
                value={value}
                placeholder={codeSamples.bulkGenerateKeys.duration}
                onChange={(event) => onChange(event.target.value)}
                onBlur={onBlur}
                disabled={isSubmitting}
              />
            )}
          </FormField>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <FormField
              control={form.control}
              name="maxBudget"
              label={t("teams.bulkGenerateKeys.fields.maxBudget.label")}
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
            <FormField
              control={form.control}
              name="tpmLimit"
              label={t("teams.bulkGenerateKeys.fields.tpmLimit.label")}
            >
              {({ ref, value, onChange, onBlur, id, ...rest }) => (
                <Input
                  ref={ref}
                  id={id}
                  {...rest}
                  inputMode="numeric"
                  value={value}
                  onChange={(event) => onChange(event.target.value)}
                  onBlur={onBlur}
                  disabled={isSubmitting}
                />
              )}
            </FormField>
            <FormField
              control={form.control}
              name="rpmLimit"
              label={t("teams.bulkGenerateKeys.fields.rpmLimit.label")}
            >
              {({ ref, value, onChange, onBlur, id, ...rest }) => (
                <Input
                  ref={ref}
                  id={id}
                  {...rest}
                  inputMode="numeric"
                  value={value}
                  onChange={(event) => onChange(event.target.value)}
                  onBlur={onBlur}
                  disabled={isSubmitting}
                />
              )}
            </FormField>
          </div>
          <FormField
            control={form.control}
            name="sendInviteEmail"
            label={t("teams.bulkGenerateKeys.fields.sendEmail.label")}
            orientation="horizontal"
          >
            {({ ref, value, onChange, onBlur, id, ...rest }) => (
              <Checkbox
                ref={ref}
                id={id}
                {...rest}
                checked={value}
                onCheckedChange={(checked) => onChange(checked === true)}
                onBlur={onBlur}
                disabled={isSubmitting}
              />
            )}
          </FormField>
          {sendInviteEmail && withoutEmail.length > 0 && (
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
          <FormErrorAlert message={form.formState.errors.root?.serverError?.message} />
          <FormFooter
            isSubmitting={isSubmitting}
            cancelLabel={t("teams.bulkGenerateKeys.cancel")}
            onCancel={handleClose}
            submitLabel={t("teams.bulkGenerateKeys.create")}
            submittingLabel={t("teams.bulkGenerateKeys.creating")}
          />
        </form>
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
            <Button onClick={handleClose}>{t("teams.bulkGenerateKeys.results.done")}</Button>
          </DialogFooter>
        </>
      )}
    </FormDialog>
  );
}
