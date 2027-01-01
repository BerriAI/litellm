"use client";

import type { ParseKeys } from "i18next";
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useUpdateUserBanner } from "@/app/(dashboard)/hooks/userBanner/useUpdateUserBanner";
import {
  useUserBanner,
  type UserBanner,
  type UserBannerSeverity,
  type UserBannerUpdate,
} from "@/app/(dashboard)/hooks/userBanner/useUserBanner";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import { parseErrorMessage } from "@/components/shared/errorUtils";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { FieldGroup } from "@/components/ui/field";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { SEVERITY_ICONS, UserBannerMarkdown } from "@/components/UserBanner";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toUserBannerFields } from "./mapper";
import { createUserBannerSchema } from "./schema";

const SEVERITY_LABELS: Record<UserBannerSeverity, ParseKeys> = {
  info: "adminPanel.userBannerSettings.severity.options.info",
  warning: "adminPanel.userBannerSettings.severity.options.warning",
  error: "adminPanel.userBannerSettings.severity.options.error",
};

const SEVERITY_ITEMS = (Object.keys(SEVERITY_LABELS) as UserBannerSeverity[]).map((severity) => ({
  value: severity,
  label: SEVERITY_LABELS[severity],
}));

const EMPTY_BANNER: UserBanner = { enabled: false, message: "", severity: "info", revision: "" };

const SERVER_FIELD_MAP = {
  enabled: "enabled",
  message: "message",
  severity: "severity",
} as const;

export default function UserBannerSettings() {
  const { accessToken } = useAuthorized();
  const { data: banner, isLoading } = useUserBanner(accessToken);
  const { mutateAsync: saveBannerAsync } = useUpdateUserBanner(accessToken);
  const persisted = banner ?? EMPTY_BANNER;

  return <UserBannerSettingsForm persisted={persisted} isLoading={isLoading} saveBannerAsync={saveBannerAsync} />;
}

interface UserBannerSettingsFormProps {
  persisted: UserBanner;
  isLoading: boolean;
  saveBannerAsync: (banner: UserBannerUpdate) => Promise<UserBanner>;
}

function UserBannerSettingsForm({ persisted, isLoading, saveBannerAsync }: UserBannerSettingsFormProps) {
  const { t } = useTranslation();
  const schema = useMemo(() => createUserBannerSchema(t("adminPanel.userBannerSettings.message.missing")), [t]);
  const form = useZodForm(schema, {
    mode: "onTouched",
    defaultValues: toUserBannerFields(persisted),
  });
  const [saved, setSaved] = useState(false);
  const lastPersistedKeyRef = useRef(JSON.stringify(persisted));

  useEffect(() => {
    const nextKey = JSON.stringify(persisted);
    if (nextKey === lastPersistedKeyRef.current) {
      return;
    }
    lastPersistedKeyRef.current = nextKey;
    if (!form.formState.isDirty) {
      form.reset(toUserBannerFields(persisted));
    }
  }, [persisted, form]);

  useEffect(() => {
    const subscription = form.watch((_values, { type }) => {
      if (type === "change") {
        setSaved(false);
      }
    });
    return () => subscription.unsubscribe();
  }, [form]);

  const enabledValue = form.watch("enabled");
  const messageValue = form.watch("message");
  const severityValue = form.watch("severity");

  const { isSubmitting, onSubmit: handleSubmit } = useFormSubmitLock(form, async (values) => {
    setSaved(false);
    form.clearErrors("root");
    try {
      await saveBannerAsync(values);
      if (JSON.stringify(form.getValues()) === JSON.stringify(values)) {
        form.reset(values);
        setSaved(true);
      } else {
        form.reset(values, { keepValues: true });
      }
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: SERVER_FIELD_MAP,
        fallbackMessage: parseErrorMessage(error),
      });
    }
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle>{t("adminPanel.userBannerSettings.title")}</CardTitle>
        <CardDescription>{t("adminPanel.userBannerSettings.description")}</CardDescription>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <Skeleton className="h-40 w-full" />
        ) : (
          <form onSubmit={handleSubmit} noValidate>
            <FieldGroup className="gap-4">
              <FormField
                control={form.control}
                name="enabled"
                label={t("adminPanel.userBannerSettings.publish")}
                orientation="horizontal"
              >
                {({
                  id,
                  value,
                  onChange,
                  onBlur,
                  "aria-invalid": ariaInvalid,
                  "aria-describedby": ariaDescribedBy,
                }) => (
                  <Switch
                    id={id}
                    checked={Boolean(value)}
                    onCheckedChange={onChange}
                    onBlur={onBlur}
                    aria-label={t("adminPanel.userBannerSettings.publish")}
                    aria-invalid={ariaInvalid}
                    aria-describedby={ariaDescribedBy}
                  />
                )}
              </FormField>

              <FormField
                control={form.control}
                name="message"
                label={t("adminPanel.userBannerSettings.message.label")}
                required={enabledValue}
              >
                {({ ref, onChange, onBlur, ...control }) => (
                  <Textarea
                    {...control}
                    ref={ref}
                    maxLength={4000}
                    rows={3}
                    placeholder={t("adminPanel.userBannerSettings.message.placeholder")}
                    onChange={(event) => onChange(event.target.value)}
                    onBlur={onBlur}
                  />
                )}
              </FormField>

              <FormField
                control={form.control}
                name="severity"
                label={t("adminPanel.userBannerSettings.severity.label")}
              >
                {({
                  id,
                  ref,
                  value,
                  onChange,
                  onBlur,
                  "aria-invalid": ariaInvalid,
                  "aria-describedby": ariaDescribedBy,
                }) => (
                  <Select
                    items={SEVERITY_ITEMS.map((item) => ({ value: item.value, label: t(item.label) }))}
                    value={value}
                    onValueChange={(nextValue) => onChange(nextValue ?? EMPTY_BANNER.severity)}
                  >
                    <SelectTrigger
                      id={id}
                      ref={ref}
                      className="w-48"
                      aria-label={t("adminPanel.userBannerSettings.severity.ariaLabel")}
                      aria-invalid={ariaInvalid}
                      aria-describedby={ariaDescribedBy}
                      onBlur={onBlur}
                    >
                      <SelectValue placeholder={t("adminPanel.userBannerSettings.severity.placeholder")} />
                    </SelectTrigger>
                    <SelectContent>
                      {SEVERITY_ITEMS.map((item) => (
                        <SelectItem key={item.value} value={item.value}>
                          {t(item.label)}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                )}
              </FormField>

              {messageValue.trim() !== "" && (
                <div className="flex flex-col gap-2">
                  <Label>{t("adminPanel.userBannerSettings.preview")}</Label>
                  <Alert variant={severityValue}>
                    {SEVERITY_ICONS[severityValue]}
                    <AlertDescription>
                      <UserBannerMarkdown message={messageValue} />
                    </AlertDescription>
                  </Alert>
                </div>
              )}
            </FieldGroup>

            <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

            <FormFooter
              submitLabel={t("adminPanel.userBannerSettings.save")}
              submittingLabel={t("adminPanel.userBannerSettings.saving")}
              isSubmitting={isSubmitting}
              savedMessage={saved ? t("adminPanel.userBannerSettings.saved") : undefined}
              className="mt-6"
            />
          </form>
        )}
      </CardContent>
    </Card>
  );
}
