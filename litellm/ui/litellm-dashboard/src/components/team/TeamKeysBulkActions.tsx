"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Ban, CalendarClock, ChevronDown, CircleCheck, DollarSign, Gauge, ListChecks, Trash2 } from "lucide-react";
import { useId, useState, type FormEvent } from "react";
import { useController } from "react-hook-form";
import { useTranslation } from "react-i18next";

import { invalidateKeyQueries } from "@/app/(dashboard)/hooks/keys/useKeys";
import { setKeyBlockedState } from "@/app/(dashboard)/hooks/keys/useSetKeyBlockedState";
import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import { apiClient, keyDeleteCall, type BulkKeyUpdateResponse } from "@/components/networking";
import { parseErrorMessage } from "@/components/shared/errorUtils";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Field, FieldDescription, FieldError, FieldLabel, FieldSet } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toast } from "@/lib/toast";
import { captureProxySession } from "@/lib/http/controlPlaneProxy";
import { mapTeamKeyBulkEdit } from "./team-keys-bulk-edit-form/mapper";
import { emptyTeamKeysBulkInputs, teamKeysBulkEditSchema } from "./team-keys-bulk-edit-form/schema";
import {
  TEAM_KEY_BULK_LIMIT,
  applyToEachKey,
  bulkUpdateOutcomes,
  type TeamKeyBulkAction,
  type TeamKeyBulkInputs,
  type TeamKeyOutcome,
  type TeamKeyTarget,
  type TeamKeyUpdateFields,
} from "./teamKeyBulkActions";

type BulkDialog = Readonly<{
  action: TeamKeyBulkAction;
  targets: readonly TeamKeyTarget[];
  failures: readonly TeamKeyOutcome[];
}>;
type BulkRequest = Readonly<{
  action: TeamKeyBulkAction;
  targets: readonly TeamKeyTarget[];
  fields: TeamKeyUpdateFields | null;
}>;

interface TeamKeysBulkActionsProps {
  teamId: string;
  accessToken: string;
  selected: readonly TeamKeyTarget[];
  disabled: boolean;
  selectionMode: boolean;
  onSelectionModeChange: (enabled: boolean) => void;
  onKeysChanged: (tokens: readonly string[]) => void;
}

export function TeamKeysBulkActions({
  teamId,
  accessToken,
  selected,
  disabled,
  selectionMode,
  onSelectionModeChange,
  onKeysChanged,
}: TeamKeysBulkActionsProps) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const [dialog, setDialog] = useState<BulkDialog | null>(null);

  const bulkActionOptions = {
    mutationFn: async ({ action, targets, fields }: BulkRequest): Promise<TeamKeyOutcome[]> => {
      const tokens = targets.map((target) => target.token);
      if (action === "delete") {
        await keyDeleteCall(accessToken, tokens);
        return tokens.map((key) => ({ key, error: null }));
      }
      if (action === "block" || action === "unblock") {
        const isSameSession = captureProxySession();
        return applyToEachKey(
          targets,
          async (keyToken) => {
            if (!isSameSession()) throw new Error(t("controlPlane.dataplaneChanged"));
            return setKeyBlockedState(accessToken, { keyToken, blocked: action === "block" });
          },
          parseErrorMessage,
        );
      }
      const response = await apiClient.post<BulkKeyUpdateResponse>("/team/key/bulk_update", {
        accessToken,
        body: { team_id: teamId, key_ids: tokens, update_fields: fields },
      });
      return bulkUpdateOutcomes(targets, response, t("teams.virtualKeysTable.bulkActions.noResult"));
    },
    retry: false,
    onSuccess: (outcomes: TeamKeyOutcome[], { action, targets }: BulkRequest) => {
      const failures = outcomes.filter((outcome) => outcome.error !== null);
      const failedTokens = new Set(failures.map((failure) => failure.key));
      const succeeded = outcomes.filter((outcome) => outcome.error === null).map((outcome) => outcome.key);
      if (succeeded.length > 0) {
        toast.success(t(`teams.virtualKeysTable.bulkActions.success.${action}`, { count: succeeded.length }));
        onKeysChanged(succeeded);
      }
      setDialog(
        failures.length > 0
          ? { action, targets: targets.filter((target) => failedTokens.has(target.token)), failures }
          : null,
      );
    },
    onSettled: () => invalidateKeyQueries(queryClient),
  };
  const bulkAction = useMutation(bulkActionOptions);
  const isPending = bulkAction.isPending;

  const overLimit = selected.length > TEAM_KEY_BULK_LIMIT;
  const idle = !disabled && !isPending;
  const canOpen = idle && selected.length > 0 && !overLimit;

  const openDialog = (action: TeamKeyBulkAction) => {
    if (!canOpen) return;
    bulkAction.reset();
    setDialog({ action, targets: selected, failures: [] });
  };

  const closeDialog = () => {
    if (isPending) return;
    setDialog(null);
    bulkAction.reset();
  };

  const confirm = (fields: TeamKeyUpdateFields | null) => {
    if (!dialog || isPending || dialog.targets.length === 0) return;
    bulkAction.mutate({ action: dialog.action, targets: dialog.targets, fields });
  };

  const errorMessage = bulkAction.error ? parseErrorMessage(bulkAction.error) : null;

  if (!selectionMode) {
    return (
      <Button variant="outline" size="sm" onClick={() => onSelectionModeChange(true)} disabled={disabled}>
        <ListChecks />
        {t("apiKeys.virtualKeysTable.bulkActions.select")}
      </Button>
    );
  }

  return (
    <>
      <span className="text-sm text-muted-foreground" role="status">
        {t("apiKeys.virtualKeysTable.bulkDelete.selected", { count: selected.length })}
      </span>
      <Button variant="ghost" size="sm" onClick={() => onSelectionModeChange(false)} disabled={isPending}>
        {t("apiKeys.virtualKeysTable.bulkActions.cancel")}
      </Button>
      {overLimit && (
        <span className="text-sm text-destructive" role="alert">
          {t("teams.virtualKeysTable.bulkActions.limit", { limit: TEAM_KEY_BULK_LIMIT })}
        </span>
      )}
      {selected.length > 0 && (
        <DropdownMenu>
          <DropdownMenuTrigger render={<Button variant="outline" size="sm" />} disabled={!canOpen}>
            {t("apiKeys.virtualKeysTable.bulkActions.menu")}
            <ChevronDown />
          </DropdownMenuTrigger>
          <DropdownMenuContent className="min-w-44">
            <DropdownMenuItem onClick={() => openDialog("budget")}>
              <DollarSign />
              {t("teams.virtualKeysTable.bulkActions.menu.budget")}
            </DropdownMenuItem>
            <DropdownMenuItem onClick={() => openDialog("rateLimits")}>
              <Gauge />
              {t("teams.virtualKeysTable.bulkActions.menu.rateLimits")}
            </DropdownMenuItem>
            <DropdownMenuItem onClick={() => openDialog("expiry")}>
              <CalendarClock />
              {t("teams.virtualKeysTable.bulkActions.menu.expiry")}
            </DropdownMenuItem>
            <DropdownMenuSeparator />
            <DropdownMenuItem onClick={() => openDialog("block")}>
              <Ban />
              {t("teams.virtualKeysTable.bulkActions.menu.block")}
            </DropdownMenuItem>
            <DropdownMenuItem onClick={() => openDialog("unblock")}>
              <CircleCheck />
              {t("teams.virtualKeysTable.bulkActions.menu.unblock")}
            </DropdownMenuItem>
            <DropdownMenuSeparator />
            <DropdownMenuItem variant="destructive" onClick={() => openDialog("delete")}>
              <Trash2 />
              {t("teams.virtualKeysTable.bulkActions.menu.delete")}
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      )}
      <DeleteResourceModal
        isOpen={dialog?.action === "delete"}
        title={t("teams.virtualKeysTable.bulkActions.titles.delete", { count: dialog?.targets.length ?? 0 })}
        alertMessage={t("apiKeys.virtualKeysTable.bulkDelete.warning")}
        message={t("apiKeys.virtualKeysTable.bulkDelete.message")}
        resourceInformationTitle={t("apiKeys.virtualKeysTable.bulkDelete.selected", {
          count: dialog?.targets.length ?? 0,
        })}
        resourceInformation={(dialog?.targets ?? []).map((target, index) => ({
          label: t("apiKeys.virtualKeysTable.bulkDelete.keyAlias", { number: index + 1 }),
          value: target.key_alias || target.token,
          code: !target.key_alias,
        }))}
        onCancel={closeDialog}
        onOk={() => confirm(null)}
        confirmLoading={isPending}
        requiredConfirmation={t("apiKeys.virtualKeysTable.bulkDelete.requiredConfirmation")}
        errorMessage={errorMessage}
      />
      {dialog && dialog.action !== "delete" && (
        <TeamKeysBulkDialog
          key={dialog.action}
          action={dialog.action}
          targets={dialog.targets}
          failures={dialog.failures}
          pending={isPending}
          errorMessage={errorMessage}
          onCancel={closeDialog}
          onConfirm={confirm}
        />
      )}
    </>
  );
}

interface TeamKeysBulkDialogProps {
  action: Exclude<TeamKeyBulkAction, "delete">;
  targets: readonly TeamKeyTarget[];
  failures: readonly TeamKeyOutcome[];
  pending: boolean;
  errorMessage: string | null;
  onCancel: () => void;
  onConfirm: (fields: TeamKeyUpdateFields | null) => void;
}

function TeamKeysBulkDialog({
  action,
  targets,
  failures,
  pending,
  errorMessage,
  onCancel,
  onConfirm,
}: TeamKeysBulkDialogProps) {
  const { t } = useTranslation();
  const fieldId = useId();
  const { control } = useZodForm(teamKeysBulkEditSchema, { defaultValues: emptyTeamKeysBulkInputs });
  const { field: budgetField } = useController({ control, name: "budget" });
  const { field: tpmField } = useController({ control, name: "tpm" });
  const { field: rpmField } = useController({ control, name: "rpm" });
  const { field: durationField } = useController({ control, name: "duration" });
  const inputs: TeamKeyBulkInputs = {
    budget: budgetField.value,
    tpm: tpmField.value,
    rpm: rpmField.value,
    duration: durationField.value,
  };
  const isEdit = action !== "block" && action !== "unblock";
  const fields = isEdit ? mapTeamKeyBulkEdit(action, inputs) : null;
  const touched = Object.values(inputs).some((value) => value !== "");
  const invalid = isEdit && touched && fields === null;
  const complete = !isEdit || fields !== null;
  const canApply = !pending && targets.length > 0 && complete;

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (canApply) onConfirm(fields);
  };

  return (
    <Dialog open onOpenChange={(open) => !open && !pending && onCancel()}>
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto" showCloseButton={!pending}>
        <DialogHeader>
          <DialogTitle>
            {t(`teams.virtualKeysTable.bulkActions.titles.${action}`, { count: targets.length })}
          </DialogTitle>
          <DialogDescription>{t(`teams.virtualKeysTable.bulkActions.descriptions.${action}`)}</DialogDescription>
        </DialogHeader>
        <ul className="max-h-28 space-y-1 overflow-y-auto rounded-lg border border-border bg-muted/30 p-3 text-sm text-muted-foreground">
          {targets.map((target) => (
            <li key={target.token} className="break-all">
              {target.key_alias || target.token}
            </li>
          ))}
        </ul>
        <form onSubmit={submit} className="space-y-6" aria-busy={pending}>
          {isEdit && (
            <FieldSet disabled={pending}>
              {action === "budget" && (
                <Field data-invalid={invalid}>
                  <FieldLabel htmlFor={`${fieldId}-budget`}>
                    {t("teams.virtualKeysTable.bulkActions.fields.budget")}
                  </FieldLabel>
                  <Input
                    id={`${fieldId}-budget`}
                    type="number"
                    min={0}
                    step="any"
                    value={budgetField.value}
                    onChange={(event) => budgetField.onChange(event.target.value)}
                    aria-invalid={invalid}
                  />
                </Field>
              )}
              {action === "rateLimits" && (
                <>
                  <Field data-invalid={invalid}>
                    <FieldLabel htmlFor={`${fieldId}-tpm`}>
                      {t("teams.virtualKeysTable.bulkActions.fields.tpm")}
                    </FieldLabel>
                    <Input
                      id={`${fieldId}-tpm`}
                      type="number"
                      min={0}
                      step={1}
                      value={tpmField.value}
                      onChange={(event) => tpmField.onChange(event.target.value)}
                      aria-invalid={invalid}
                    />
                  </Field>
                  <Field data-invalid={invalid}>
                    <FieldLabel htmlFor={`${fieldId}-rpm`}>
                      {t("teams.virtualKeysTable.bulkActions.fields.rpm")}
                    </FieldLabel>
                    <Input
                      id={`${fieldId}-rpm`}
                      type="number"
                      min={0}
                      step={1}
                      value={rpmField.value}
                      onChange={(event) => rpmField.onChange(event.target.value)}
                      aria-invalid={invalid}
                    />
                    <FieldDescription>{t("teams.virtualKeysTable.bulkActions.fields.rateLimitsHint")}</FieldDescription>
                  </Field>
                </>
              )}
              {action === "expiry" && (
                <Field data-invalid={invalid}>
                  <FieldLabel htmlFor={`${fieldId}-duration`}>
                    {t("teams.virtualKeysTable.bulkActions.fields.duration")}
                  </FieldLabel>
                  <Input
                    id={`${fieldId}-duration`}
                    value={durationField.value}
                    onChange={(event) => durationField.onChange(event.target.value)}
                    aria-invalid={invalid}
                  />
                  <FieldDescription>{t("teams.virtualKeysTable.bulkActions.fields.durationHint")}</FieldDescription>
                </Field>
              )}
              {invalid && <FieldError>{t(`teams.virtualKeysTable.bulkActions.invalid.${action}`)}</FieldError>}
            </FieldSet>
          )}
          {errorMessage && <FieldError>{errorMessage}</FieldError>}
          {failures.length > 0 && (
            <div role="alert" className="space-y-2 text-sm text-destructive">
              <p>{t("teams.virtualKeysTable.bulkActions.partialFailure", { count: failures.length })}</p>
              <ul className="max-h-40 space-y-3 overflow-y-auto">
                {failures.map((failure) => (
                  <li key={failure.key} className="space-y-1 break-words">
                    <p className="font-medium">
                      {targets.find((target) => target.token === failure.key)?.key_alias || failure.key}
                    </p>
                    <p className="whitespace-pre-wrap">{failure.error}</p>
                  </li>
                ))}
              </ul>
            </div>
          )}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={onCancel} disabled={pending}>
              {t("apiKeys.virtualKeysTable.bulkEdit.cancel")}
            </Button>
            <Button type="submit" disabled={!canApply}>
              {pending
                ? t("apiKeys.virtualKeysTable.bulkEdit.pending")
                : t("apiKeys.virtualKeysTable.bulkEdit.apply", { count: targets.length })}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
