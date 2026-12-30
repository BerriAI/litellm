"use client";

import { CircleMinus, Plus } from "lucide-react";
import { useFieldArray } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { z } from "zod";

import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { useUpdateUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUpdateUISettings";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { Alert, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import { FormField } from "@/components/shared/form/FormField";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { useZodForm } from "@/lib/forms/useZodForm";
import { gatewayUrlSchema, parseGatewayUrls, type GatewayUrl } from "@/lib/gatewayUrls";
import { toast } from "@/lib/toast";

export default function GatewayUrlsSettings() {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const { data, isLoading, error } = useUISettings();
  const { mutate: saveSettings, isPending } = useUpdateUISettings(accessToken);
  const savedUrls = parseGatewayUrls(data?.values);

  return (
    <Card>
      <CardHeader>
        <CardTitle>{t("adminPanel.gatewayUrls.title")}</CardTitle>
        <CardDescription>{t("adminPanel.gatewayUrls.description")}</CardDescription>
      </CardHeader>
      <CardContent>
        {isLoading && <Skeleton className="h-16 w-full" />}
        {!isLoading && !data && (
          <Alert variant="error">
            <AlertTitle>{t("adminPanel.uiSettings.errors.loadFailed")}</AlertTitle>
            {error instanceof Error && <AlertDescription>{error.message}</AlertDescription>}
          </Alert>
        )}
        {data && (
          <GatewayUrlsForm
            key={JSON.stringify(savedUrls)}
            savedUrls={savedUrls}
            isPending={isPending}
            saveSettings={saveSettings}
          />
        )}
      </CardContent>
    </Card>
  );
}

interface GatewayUrlsFormProps {
  savedUrls: readonly GatewayUrl[];
  isPending: boolean;
  saveSettings: ReturnType<typeof useUpdateUISettings>["mutate"];
}

function GatewayUrlsForm({ savedUrls, isPending, saveSettings }: GatewayUrlsFormProps) {
  const { t } = useTranslation();
  const entrySchema = gatewayUrlSchema({
    nameRequired: t("adminPanel.gatewayUrls.errors.nameRequired"),
    urlInvalid: t("adminPanel.gatewayUrls.errors.urlInvalid"),
  });
  const form = useZodForm(z.object({ gateway_urls: z.array(entrySchema) }), {
    defaultValues: { gateway_urls: [...savedUrls] },
  });
  const { fields, append, remove } = useFieldArray({ control: form.control, name: "gateway_urls" });
  const submit = form.handleSubmit((values) =>
    saveSettings(values, {
      onSuccess: () => {
        form.reset(values);
        toast.success(t("adminPanel.gatewayUrls.toasts.updated"));
      },
      onError: (error) => {
        toast.fromError(error);
      },
    }),
  );

  return (
    <form onSubmit={(event) => void submit(event)} className="space-y-4">
      {fields.map((row, index) => (
        <div key={row.id} className="flex items-start gap-2">
          <FormField
            control={form.control}
            name={`gateway_urls.${index}.name`}
            label={t("adminPanel.gatewayUrls.name")}
            className="w-40"
          >
            {(field) => <Input {...field} disabled={isPending} placeholder="US" />}
          </FormField>
          <FormField
            control={form.control}
            name={`gateway_urls.${index}.url`}
            label={t("adminPanel.gatewayUrls.url")}
            className="flex-1"
          >
            {(field) => <Input {...field} disabled={isPending} placeholder="https://us.gateway.example.com" />}
          </FormField>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            disabled={isPending}
            aria-label={t("adminPanel.gatewayUrls.remove", { position: index + 1 })}
            className="mt-8 text-destructive"
            onClick={() => remove(index)}
          >
            <CircleMinus className="size-4" />
          </Button>
        </div>
      ))}
      <Button
        type="button"
        variant="outline"
        className="w-full border-dashed"
        disabled={isPending}
        onClick={() => append({ name: "", url: "" })}
      >
        <Plus className="size-4" />
        {t("adminPanel.gatewayUrls.add")}
      </Button>
      <div className="flex justify-end">
        <Button type="submit" disabled={isPending || !form.formState.isDirty}>
          {isPending ? t("adminPanel.gatewayUrls.saving") : t("adminPanel.gatewayUrls.save")}
        </Button>
      </div>
    </form>
  );
}
