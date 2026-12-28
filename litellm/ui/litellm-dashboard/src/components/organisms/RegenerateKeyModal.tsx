import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { Alert, AlertTitle } from "@/components/shared/Alert";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Check, CircleHelp, Copy, RefreshCw, TriangleAlert } from "lucide-react";
import React, { useEffect, useMemo, useState } from "react";
import { useWatch } from "react-hook-form";
import { useTranslation } from "react-i18next";
import type { ParseKeys, TFunction } from "i18next";
import { CopyToClipboard } from "react-copy-to-clipboard";
import { z } from "zod";
import { KeyResponse } from "../key_team_helpers/key_list";
import { toast } from "@/lib/toast";
import { regenerateKeyCall } from "../networking";
import { FieldGroup } from "@/components/ui/field";
import { FormField } from "@/components/shared/form/FormField";
import { Input } from "@/components/ui/input";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { useZodForm } from "@/lib/forms/useZodForm";
import { calculateExpiryPreviewFromDuration, formatExpiresUtc, isKeyExpired } from "@/utils/keyExpiryUtils";
import {
  buildRegenerateKeyPayload,
  buildRotationOnlyPayload,
  type RegenerateKeyFormValues,
} from "./regenerateKeyPayload";

const DURATION_PATTERN = /^(\d+(s|m|h|d|w|mo))?$/;
const DURATION_MESSAGE: ParseKeys = "regenerateKeyModal.validation.duration";
const EXPIRED_DURATION_MESSAGE: ParseKeys = "regenerateKeyModal.validation.expiredDurationRequired";

const EMPTY_VALUES: RegenerateKeyFormValues = {
  key_alias: undefined,
  max_budget: undefined,
  tpm_limit: undefined,
  rpm_limit: undefined,
  duration: "",
  grace_period: "",
};

const buildSchema = (
  keyIsExpired: boolean,
  t: TFunction,
): z.ZodType<RegenerateKeyFormValues, RegenerateKeyFormValues> => {
  const shape = {
    key_alias: z.string().nullish(),
    max_budget: z.number().nullish(),
    tpm_limit: z.number().nullish(),
    rpm_limit: z.number().nullish(),
    duration: keyIsExpired
      ? z.string().min(1, t(EXPIRED_DURATION_MESSAGE)).regex(DURATION_PATTERN, t(DURATION_MESSAGE))
      : z.string().regex(DURATION_PATTERN, t(DURATION_MESSAGE)),
    grace_period: z.string().regex(DURATION_PATTERN, t(DURATION_MESSAGE)),
  };

  return z.object(shape);
};

const labelWithHint = (label: string, hint: string): React.ReactNode => (
  <>
    {label}
    <Tooltip>
      <TooltipTrigger render={<CircleHelp className="size-3.5 shrink-0 cursor-help text-muted-foreground" />} />
      <TooltipContent>{hint}</TooltipContent>
    </Tooltip>
  </>
);

interface RegenerateKeyModalProps {
  selectedToken: KeyResponse | null;
  visible: boolean;
  rotationOnly?: boolean;
  onClose: () => void;
  onKeyUpdate?: (updatedKeyData: Partial<KeyResponse>) => void;
}

export function RegenerateKeyModal({
  selectedToken,
  visible,
  rotationOnly = false,
  onClose,
  onKeyUpdate,
}: RegenerateKeyModalProps) {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const [regeneratedKey, setRegeneratedKey] = useState<string | null>(null);
  const [isRegenerating, setIsRegenerating] = useState(false);
  const [copied, setCopied] = useState(false);

  const keyIsExpired = isKeyExpired(selectedToken?.expires);
  const schema = useMemo(() => buildSchema(keyIsExpired && !rotationOnly, t), [keyIsExpired, rotationOnly, t]);
  const form = useZodForm(schema, { defaultValues: EMPTY_VALUES });
  const durationValue = useWatch({ control: form.control, name: "duration" });

  useEffect(() => {
    if (visible && selectedToken && accessToken) {
      const seededValues: RegenerateKeyFormValues = {
        key_alias: selectedToken.key_alias,
        max_budget: selectedToken.max_budget,
        tpm_limit: selectedToken.tpm_limit,
        rpm_limit: selectedToken.rpm_limit,
        duration: selectedToken.duration || "",
        grace_period: "",
      };
      form.reset(rotationOnly ? EMPTY_VALUES : seededValues);
    }
  }, [visible, selectedToken, form, accessToken, rotationOnly]);

  const newExpiryTime = durationValue ? calculateExpiryPreviewFromDuration(durationValue) : null;

  const submitRegenerateKey = async (values: RegenerateKeyFormValues) => {
    if (!selectedToken || !accessToken) return;

    const formValues = rotationOnly
      ? buildRotationOnlyPayload(values)
      : buildRegenerateKeyPayload(values, selectedToken.max_budget);
    try {
      const response = await regenerateKeyCall(accessToken, selectedToken.token || selectedToken.token_id, formValues);
      setRegeneratedKey(response.key);
      toast.success(t("regenerateKeyModal.toasts.regenerated"));

      // Build the update payload. Spread the API response first so any new
      // fields it returns (new token, timestamps, etc.) are captured, then
      // override with the explicit form values — the user's just-submitted
      // edits must win over whatever the API echoes back.
      // expires must come from the API (an ISO string), never the locale-
      // formatted preview, otherwise downstream expiry parsing breaks.
      const updatedKeyData: Partial<KeyResponse> = {
        ...response,
        token: response.token_id || response.token || selectedToken.token,
        key_name: response.key,
        max_budget: "max_budget" in formValues ? formValues.max_budget : selectedToken.max_budget,
        tpm_limit: "tpm_limit" in formValues ? formValues.tpm_limit : selectedToken.tpm_limit,
        rpm_limit: "rpm_limit" in formValues ? formValues.rpm_limit : selectedToken.rpm_limit,
        expires: response.expires ?? selectedToken.expires,
      };

      // Update the parent component with new key data
      if (onKeyUpdate) {
        onKeyUpdate(updatedKeyData);
      }

      setIsRegenerating(false);
    } catch (error) {
      setIsRegenerating(false); // Reset regenerating state on error
      console.error("Error regenerating key:", error);
      toast.fromError(error);
    }
  };

  const handleRegenerateKey = () => {
    if (!selectedToken || !accessToken) return;

    setIsRegenerating(true);
    void form.handleSubmit(submitRegenerateKey, () => setIsRegenerating(false))();
  };

  const handleClose = () => {
    setRegeneratedKey(null);
    setIsRegenerating(false);
    setCopied(false);
    form.reset(EMPTY_VALUES);
    onClose();
  };

  const handleCopyKey = () => {
    setCopied(true);
  };

  const gracePeriodField = (
    <FormField
      control={form.control}
      name="grace_period"
      label={labelWithHint(t("regenerateKeyModal.form.gracePeriod"), t("regenerateKeyModal.form.gracePeriodHint"))}
      description={<span className="text-xs">{t("regenerateKeyModal.form.gracePeriodRecommendation")}</span>}
    >
      {({ ref, ...field }) => (
        <Input {...field} ref={ref} placeholder={t("regenerateKeyModal.form.gracePeriodPlaceholder")} />
      )}
    </FormField>
  );

  return (
    <Dialog open={visible} onOpenChange={(open) => !open && handleClose()} disablePointerDismissal>
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[520px]">
        <DialogHeader>
          <DialogTitle>{t("regenerateKeyModal.title")}</DialogTitle>
        </DialogHeader>
        {regeneratedKey ? (
          <div className="flex flex-col gap-4">
            <Alert variant="warning">
              <TriangleAlert />
              <AlertTitle>{t("regenerateKeyModal.result.saveNow")}</AlertTitle>
            </Alert>

            <div className="flex flex-col gap-0.5">
              <span className="text-xs text-muted-foreground">{t("regenerateKeyModal.result.keyAlias")}</span>
              <span className="text-sm text-foreground">
                {selectedToken?.key_alias || t("regenerateKeyModal.result.noAlias")}
              </span>
            </div>

            <div className="flex flex-col gap-1.5">
              <span className="text-xs text-muted-foreground">{t("regenerateKeyModal.result.virtualKey")}</span>
              <div className="rounded-md border border-border bg-muted px-4 py-3.5 font-mono text-base break-all text-foreground">
                {regeneratedKey}
              </div>
            </div>
          </div>
        ) : (
          <TooltipProvider>
            <form onSubmit={(event) => event.preventDefault()} noValidate className="mt-1">
              <FieldGroup>
                {rotationOnly ? (
                  gracePeriodField
                ) : (
                  <>
                    <FormField control={form.control} name="key_alias" label={t("regenerateKeyModal.form.keyAlias")}>
                      {({ ref, value, ...field }) => <Input {...field} ref={ref} value={value ?? ""} disabled />}
                    </FormField>

                    <div className="grid grid-cols-3 gap-3">
                      <FormField
                        control={form.control}
                        name="max_budget"
                        label={t("regenerateKeyModal.form.maxBudget")}
                      >
                        {({ ref, value, onChange, ...field }) => (
                          <Input
                            {...field}
                            ref={ref}
                            type="number"
                            step={0.01}
                            value={value ?? ""}
                            onChange={(event) =>
                              onChange(event.target.value === "" ? null : event.target.valueAsNumber)
                            }
                          />
                        )}
                      </FormField>

                      <FormField control={form.control} name="tpm_limit" label={t("regenerateKeyModal.form.tpmLimit")}>
                        {({ ref, value, onChange, ...field }) => (
                          <Input
                            {...field}
                            ref={ref}
                            type="number"
                            value={value ?? ""}
                            onChange={(event) =>
                              onChange(event.target.value === "" ? null : event.target.valueAsNumber)
                            }
                          />
                        )}
                      </FormField>

                      <FormField control={form.control} name="rpm_limit" label={t("regenerateKeyModal.form.rpmLimit")}>
                        {({ ref, value, onChange, ...field }) => (
                          <Input
                            {...field}
                            ref={ref}
                            type="number"
                            value={value ?? ""}
                            onChange={(event) =>
                              onChange(event.target.value === "" ? null : event.target.valueAsNumber)
                            }
                          />
                        )}
                      </FormField>
                    </div>

                    <div className="grid grid-cols-2 gap-3">
                      <FormField
                        control={form.control}
                        name="duration"
                        label={t("regenerateKeyModal.form.expireKey")}
                        description={
                          <span className="flex flex-col gap-0.5 text-xs">
                            <span className={keyIsExpired ? "text-destructive" : "text-muted-foreground"}>
                              {t("regenerateKeyModal.form.currentExpiry")}
                              {selectedToken?.expires
                                ? formatExpiresUtc(selectedToken.expires)
                                : t("regenerateKeyModal.form.never")}
                              {keyIsExpired && t("regenerateKeyModal.form.expiredSuffix")}
                            </span>
                            {newExpiryTime && (
                              <span className="text-success">
                                {t("regenerateKeyModal.form.newExpiry")}
                                {newExpiryTime}
                              </span>
                            )}
                          </span>
                        }
                      >
                        {({ ref, ...field }) => (
                          <Input {...field} ref={ref} placeholder={t("regenerateKeyModal.form.durationPlaceholder")} />
                        )}
                      </FormField>

                      {gracePeriodField}
                    </div>
                  </>
                )}
              </FieldGroup>
            </form>
          </TooltipProvider>
        )}
        <DialogFooter>
          {regeneratedKey ? (
            <>
              <Button variant="outline" onClick={handleClose}>
                {t("regenerateKeyModal.actions.close")}
              </Button>
              <CopyToClipboard text={regeneratedKey} onCopy={handleCopyKey}>
                <Button>
                  {copied ? <Check /> : <Copy />}
                  {copied ? t("regenerateKeyModal.actions.copied") : t("regenerateKeyModal.actions.copyKey")}
                </Button>
              </CopyToClipboard>
            </>
          ) : (
            <>
              <Button variant="outline" onClick={handleClose}>
                {t("regenerateKeyModal.actions.cancel")}
              </Button>
              <Button onClick={handleRegenerateKey} disabled={isRegenerating} aria-busy={isRegenerating}>
                <RefreshCw />
                {t("regenerateKeyModal.actions.regenerate")}
              </Button>
            </>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
