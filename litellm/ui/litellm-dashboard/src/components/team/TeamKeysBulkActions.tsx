"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Ban, CalendarClock, ChevronDown, CircleCheck, DollarSign, Gauge, ListChecks, Trash2 } from "lucide-react";
import { useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { useDeleteKeys } from "@/app/(dashboard)/hooks/keys/useDeleteKeys";
import { invalidateKeyQueries } from "@/app/(dashboard)/hooks/keys/useKeys";
import { setKeyBlockedState } from "@/app/(dashboard)/hooks/keys/useSetKeyBlockedState";
import { useBulkUpdateTeamKeys } from "@/app/(dashboard)/hooks/teams/useBulkUpdateTeamKeys";
import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import { parseErrorMessage } from "@/components/shared/errorUtils";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { FieldSet } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { captureProxySession } from "@/lib/http/controlPlaneProxy";
import { toast } from "@/lib/toast";
import { mapTeamKeyBulkEdit } from "./team-keys-bulk-edit-form/mapper";
import { buildTeamKeysBulkEditSchema, emptyTeamKeysBulkInputs } from "./team-keys-bulk-edit-form/schema";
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

const TEAM_KEYS_SERVER_FIELD_MAP: Record<string, keyof TeamKeyBulkInputs> = {
  max_budget: "budget",
  "update_fields.max_budget": "budget",
  tpm_limit: "tpm",
  "update_fields.tpm_limit": "tpm",
  rpm_limit: "rpm",
  "update_fields.rpm_limit": "rpm",
  duration: "duration",
  "update_fields.duration": "duration",
};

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
  const submitLockRef = useRef(false);
  const deleteKeys = useDeleteKeys();
  const bulkUpdateTeamKeys = useBulkUpdateTeamKeys();
  const blockKeys = useMutation<TeamKeyOutcome[], Error, { blocked: boolean; targets: readonly TeamKeyTarget[] }>({
    mutationFn: async ({ blocked, targets }) => {
      const isSameSession = captureProxySession();
      return applyToEachKey(
        targets,
        async (keyToken) => {
          if (!isSameSession()) throw new Error(t("controlPlane.dataplaneChanged"));
          return setKeyBlockedState(accessToken, { keyToken, blocked });
        },
        parseErrorMessage,
      );
    },
    retry: false,
    onSettled: () => invalidateKeyQueries(queryClient),
  });

  const isPending = deleteKeys.isPending || bulkUpdateTeamKeys.isPending || blockKeys.isPending;

  const overLimit = selected.length > TEAM_KEY_BULK_LIMIT;
  const idle = !disabled && !isPending;
  const canOpen = idle && selected.length > 0 && !overLimit;

  const resetMutations = () => {
    deleteKeys.reset();
    bulkUpdateTeamKeys.reset();
    blockKeys.reset();
  };

  const openDialog = (action: TeamKeyBulkAction) => {
    if (!canOpen) return;
    resetMutations();
    setDialog({ action, targets: selected, failures: [] });
  };

  const closeDialog = () => {
    if (isPending) return;
    setDialog(null);
    resetMutations();
  };

  const applyOutcomes = (
    action: TeamKeyBulkAction,
    targets: readonly TeamKeyTarget[],
    outcomes: readonly TeamKeyOutcome[],
  ) => {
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
  };

  const confirm = async (fields: TeamKeyUpdateFields | null): Promise<void> => {
    if (!dialog || dialog.targets.length === 0) return;
    if (isPending || submitLockRef.current) return;
    submitLockRef.current = true;
    const { action, targets } = dialog;
    const tokens = targets.map((target) => target.token);

    try {
      if (action === "delete") {
        await deleteKeys.mutateAsync({ keys: tokens });
        applyOutcomes(
          action,
          targets,
          tokens.map((key) => ({ key, error: null })),
        );
        return;
      }

      if (action === "block" || action === "unblock") {
        const outcomes = await blockKeys.mutateAsync({ blocked: action === "block", targets });
        applyOutcomes(action, targets, outcomes);
        return;
      }

      if (!fields) return;
      const response = await bulkUpdateTeamKeys.mutateAsync({
        team_id: teamId,
        key_ids: tokens,
        update_fields: fields,
      });
      const outcomes = bulkUpdateOutcomes(targets, response, t("teams.virtualKeysTable.bulkActions.noResult"));
      applyOutcomes(action, targets, outcomes);
    } finally {
      submitLockRef.current = false;
    }
  };

  const deleteErrorMessage = deleteKeys.error ? parseErrorMessage(deleteKeys.error) : null;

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
        onOk={() => {
          void confirm(null).catch(() => undefined);
        }}
        confirmLoading={isPending}
        requiredConfirmation={t("apiKeys.virtualKeysTable.bulkDelete.requiredConfirmation")}
        errorMessage={deleteErrorMessage}
      />
      {dialog && dialog.action !== "delete" && (
        <TeamKeysBulkDialog
          key={dialog.action}
          action={dialog.action}
          targets={dialog.targets}
          failures={dialog.failures}
          pending={isPending}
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
  onCancel: () => void;
  onConfirm: (fields: TeamKeyUpdateFields | null) => Promise<void>;
}

function TeamKeysBulkDialog({
  action,
  targets,
  failures,
  pending,
  onCancel,
  onConfirm,
}: TeamKeysBulkDialogProps) {
  const { t } = useTranslation();
  const schema = useMemo(() => buildTeamKeysBulkEditSchema(action, t), [action, t]);
  const form = useZodForm(schema, {
    defaultValues: emptyTeamKeysBulkInputs,
    mode: "onTouched",
  });
  const isEdit = action !== "block" && action !== "unblock";

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (values) => {
    if (targets.length === 0) return;
    form.clearErrors("root.serverError");
    const fields = isEdit ? mapTeamKeyBulkEdit(action, values) : null;
    try {
      await onConfirm(fields);
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: TEAM_KEYS_SERVER_FIELD_MAP,
        fallbackMessage: parseErrorMessage(error),
      });
    }
  });

  const submitting = isSubmitting || pending;

  return (
    <FormDialog
      open
      onOpenChange={(open) => {
        if (!open) onCancel();
      }}
      onReset={() => form.reset(emptyTeamKeysBulkInputs)}
      isSubmitting={submitting}
      title={t(`teams.virtualKeysTable.bulkActions.titles.${action}`, { count: targets.length })}
      description={t(`teams.virtualKeysTable.bulkActions.descriptions.${action}`)}
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto"
    >
      <ul className="max-h-28 space-y-1 overflow-y-auto rounded-lg border border-border bg-muted/30 p-3 text-sm text-muted-foreground">
        {targets.map((target) => (
          <li key={target.token} className="break-all">
            {target.key_alias || target.token}
          </li>
        ))}
      </ul>
      <form onSubmit={onSubmit} noValidate className="space-y-6" aria-busy={submitting}>
        {isEdit && (
          <FieldSet disabled={submitting}>
            {action === "budget" && (
              <FormField
                control={form.control}
                name="budget"
                label={t("teams.virtualKeysTable.bulkActions.fields.budget")}
                required
              >
                {({ ref, value, onChange, onBlur, id, ...rest }) => (
                  <Input
                    ref={ref}
                    id={id}
                    {...rest}
                    type="number"
                    min={0}
                    step="any"
                    value={value}
                    onChange={(event) => onChange(event.target.value)}
                    onBlur={onBlur}
                    disabled={submitting}
                  />
                )}
              </FormField>
            )}
            {action === "rateLimits" && (
              <>
                <FormField
                  control={form.control}
                  name="tpm"
                  label={t("teams.virtualKeysTable.bulkActions.fields.tpm")}
                >
                  {({ ref, value, onChange, onBlur, id, ...rest }) => (
                    <Input
                      ref={ref}
                      id={id}
                      {...rest}
                      type="number"
                      min={0}
                      step={1}
                      value={value}
                      onChange={(event) => onChange(event.target.value)}
                      onBlur={onBlur}
                      disabled={submitting}
                    />
                  )}
                </FormField>
                <FormField
                  control={form.control}
                  name="rpm"
                  label={t("teams.virtualKeysTable.bulkActions.fields.rpm")}
                  description={t("teams.virtualKeysTable.bulkActions.fields.rateLimitsHint")}
                >
                  {({ ref, value, onChange, onBlur, id, ...rest }) => (
                    <Input
                      ref={ref}
                      id={id}
                      {...rest}
                      type="number"
                      min={0}
                      step={1}
                      value={value}
                      onChange={(event) => onChange(event.target.value)}
                      onBlur={onBlur}
                      disabled={submitting}
                    />
                  )}
                </FormField>
              </>
            )}
            {action === "expiry" && (
              <FormField
                control={form.control}
                name="duration"
                label={t("teams.virtualKeysTable.bulkActions.fields.duration")}
                description={t("teams.virtualKeysTable.bulkActions.fields.durationHint")}
                required
              >
                {({ ref, value, onChange, onBlur, id, ...rest }) => (
                  <Input
                    ref={ref}
                    id={id}
                    {...rest}
                    value={value}
                    onChange={(event) => onChange(event.target.value)}
                    onBlur={onBlur}
                    disabled={submitting}
                  />
                )}
              </FormField>
            )}
          </FieldSet>
        )}
        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} />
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
        <FormFooter
          isSubmitting={submitting}
          submitDisabled={targets.length === 0}
          cancelLabel={t("apiKeys.virtualKeysTable.bulkEdit.cancel")}
          onCancel={onCancel}
          submitLabel={t("apiKeys.virtualKeysTable.bulkEdit.apply", { count: targets.length })}
          submittingLabel={t("apiKeys.virtualKeysTable.bulkEdit.pending")}
        />
      </form>
    </FormDialog>
  );
}
