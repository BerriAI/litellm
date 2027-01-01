import React from "react";
import { useTranslation } from "react-i18next";

import type { RetryPolicy } from "@/app/(dashboard)/hooks/routerSettings/useUpdateRetryPolicy";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

type RetryPolicyKey = keyof RetryPolicy;
type GlobalRetryPolicyObject = RetryPolicy;
type RetryPolicyObject = Record<string, RetryPolicy>;

interface ModelRetrySettingsTabProps {
  selectedModelGroup: string | null;
  setSelectedModelGroup: (selectedModelGroup: string | null) => void;
  availableModelGroups: string[];
  globalRetryPolicy: GlobalRetryPolicyObject | null;
  setGlobalRetryPolicy: React.Dispatch<React.SetStateAction<GlobalRetryPolicyObject | null>>;
  defaultRetry: number;
  modelGroupRetryPolicy: RetryPolicyObject | null;
  setModelGroupRetryPolicy: React.Dispatch<React.SetStateAction<RetryPolicyObject | null>>;
  handleSaveRetrySettings: () => void;
  onSubmit?: React.FormEventHandler<HTMLFormElement>;
  isSaving?: boolean;
  serverError?: string;
  savedMessage?: string;
}

const retryPolicyMap: Record<string, RetryPolicyKey> = {
  "BadRequestError (400)": "BadRequestErrorRetries",
  "AuthenticationError  (401)": "AuthenticationErrorRetries",
  "TimeoutError (408)": "TimeoutErrorRetries",
  "RateLimitError (429)": "RateLimitErrorRetries",
  "ContentPolicyViolationError (400)": "ContentPolicyViolationErrorRetries",
  "InternalServerError (500)": "InternalServerErrorRetries",
  "ServiceUnavailableError (503)": "ServiceUnavailableErrorRetries",
  "NotFoundError (404)": "NotFoundErrorRetries",
  "All other errors": "DefaultRetries",
};

const isValidRetryCount = (value: number) => Number.isFinite(value) && Number.isInteger(value) && value >= 0;

const ModelRetrySettingsTab = ({
  selectedModelGroup,
  setSelectedModelGroup,
  availableModelGroups,
  globalRetryPolicy,
  setGlobalRetryPolicy,
  defaultRetry,
  modelGroupRetryPolicy,
  setModelGroupRetryPolicy,
  handleSaveRetrySettings,
  onSubmit,
  isSaving = false,
  serverError,
  savedMessage,
}: ModelRetrySettingsTabProps) => {
  const { t } = useTranslation();
  const isGlobalScope = selectedModelGroup === "global";
  const scopeItems = [
    { value: "global", label: t("modelsAndEndpoints.modelRetrySettingsTab.globalDefault") },
    ...availableModelGroups.map((group) => ({ value: group, label: group })),
  ];

  const setGlobalValue = (retryPolicyKey: RetryPolicyKey, value: number | null) => {
    if (value == null) return;
    setGlobalRetryPolicy((prev) => ({ ...(prev ?? {}), [retryPolicyKey]: value }));
  };

  const setModelOverride = (retryPolicyKey: RetryPolicyKey, value: number | null) => {
    setModelGroupRetryPolicy((prev) => {
      const groupPolicy = { ...(prev?.[selectedModelGroup!] ?? {}) };
      if (value == null) {
        delete groupPolicy[retryPolicyKey];
      } else {
        groupPolicy[retryPolicyKey] = value;
      }
      return { ...(prev ?? {}), [selectedModelGroup!]: groupPolicy };
    });
  };

  const handleRetryCountChange = (retryPolicyKey: RetryPolicyKey, rawValue: string) => {
    const value = rawValue === "" ? null : Number(rawValue);
    if (value !== null && !isValidRetryCount(value)) return;
    if (isGlobalScope) setGlobalValue(retryPolicyKey, value);
    else setModelOverride(retryPolicyKey, value);
  };

  const handleFormSubmit: React.FormEventHandler<HTMLFormElement> = (event) => {
    if (onSubmit) {
      onSubmit(event);
      return;
    }
    event.preventDefault();
    handleSaveRetrySettings();
  };

  return (
    <form onSubmit={handleFormSubmit} noValidate className="space-y-6">
      <div className="flex items-center gap-3">
        <Label htmlFor="retry-policy-scope">{t("modelsAndEndpoints.modelRetrySettingsTab.scopeLabel")}</Label>
        <div className="w-48">
          <Select
            items={scopeItems}
            value={isGlobalScope ? "global" : selectedModelGroup || availableModelGroups[0]}
            onValueChange={(value) => setSelectedModelGroup(value)}
          >
            <SelectTrigger id="retry-policy-scope" className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {scopeItems.map((item) => (
                <SelectItem key={item.value} value={item.value}>
                  {item.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>

      {isGlobalScope ? (
        <div>
          <h2 className="text-lg font-semibold">{t("modelsAndEndpoints.modelRetrySettingsTab.globalTitle")}</h2>
          <p className="text-sm text-muted-foreground">
            {t("modelsAndEndpoints.modelRetrySettingsTab.globalDescription")}
          </p>
        </div>
      ) : (
        <div>
          <h2 className="text-lg font-semibold">
            {t("modelsAndEndpoints.modelRetrySettingsTab.modelTitle", { modelGroup: selectedModelGroup })}
          </h2>
          <p className="text-sm text-muted-foreground">
            {t("modelsAndEndpoints.modelRetrySettingsTab.modelDescription")}
          </p>
        </div>
      )}
      <table className="w-full">
        <tbody>
          {Object.entries(retryPolicyMap).map(([exceptionType, retryPolicyKey]) => {
            const inheritedValue = globalRetryPolicy?.[retryPolicyKey] ?? defaultRetry;
            const override = isGlobalScope ? undefined : modelGroupRetryPolicy?.[selectedModelGroup!]?.[retryPolicyKey];
            const hasOverride = override != null;

            return (
              <tr key={retryPolicyKey} className="flex items-center justify-between gap-4 border-b py-2 last:border-0">
                <td className="text-sm">
                  <span>{exceptionType}</span>
                  {!isGlobalScope && (
                    <span className="ml-2 text-xs text-muted-foreground">
                      {t("modelsAndEndpoints.modelRetrySettingsTab.inheritedValue", { value: inheritedValue })}
                    </span>
                  )}
                </td>
                <td className="flex items-center gap-2">
                  <Input
                    className="w-28"
                    type="number"
                    aria-label={t("modelsAndEndpoints.modelRetrySettingsTab.retryCountAriaLabel", { exceptionType })}
                    min={0}
                    step={1}
                    value={isGlobalScope ? inheritedValue : hasOverride ? override : ""}
                    placeholder={isGlobalScope ? undefined : String(inheritedValue)}
                    onChange={(event) => handleRetryCountChange(retryPolicyKey, event.currentTarget.value)}
                  />
                  {!isGlobalScope && hasOverride && (
                    <Button
                      type="button"
                      variant="ghost"
                      size="xs"
                      onClick={() => setModelOverride(retryPolicyKey, null)}
                    >
                      {t("modelsAndEndpoints.modelRetrySettingsTab.reset")}
                    </Button>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <FormErrorAlert message={serverError} />

      <FormFooter
        isSubmitting={isSaving}
        submitLabel={t("modelsAndEndpoints.modelRetrySettingsTab.save")}
        savedMessage={savedMessage}
        bordered
      />
    </form>
  );
};

export default ModelRetrySettingsTab;
