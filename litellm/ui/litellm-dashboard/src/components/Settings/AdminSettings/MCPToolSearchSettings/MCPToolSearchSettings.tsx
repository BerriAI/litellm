"use client";

import {
  useMCPToolSearchSettings,
  useUpdateMCPToolSearchSettings,
} from "@/app/(dashboard)/hooks/mcpToolSearchSettings/useMCPToolSearchSettings";
import { Skeleton } from "@/components/ui/skeleton";
import { CircleHelp, Info } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import { parseErrorMessage } from "@/components/shared/errorUtils";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { useEffect, useRef, useState } from "react";
import { Trans, useTranslation } from "react-i18next";
import { fetchAvailableModels, ModelGroup } from "@/components/llm_calls/fetch_models";
import { FieldGroup } from "@/components/ui/field";
import { SearchSelect } from "@/components/shared/SearchSelect";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { DEFAULT_FORM_VALUES, TOP_K_MAX, TOP_K_MIN, clampTopK, formToPayload, storedValuesToForm } from "./mapper";
import { toolSearchSchema, type ToolSearchFormValues } from "./schema";
import { codeSamples } from "@/i18n/untranslated/codeSamples";

interface MCPToolSearchSettingsProps {
  accessToken: string | null;
}

const SIMILARITY_THRESHOLD_MARKS = [0, 0.3, 0.5, 0.7, 1];

const SERVER_FIELD_MAP: Record<string, keyof ToolSearchFormValues> = {
  embedding_model: "embedding_model",
  rerank_model: "rerank_model",
  top_k: "top_k",
  similarity_threshold: "similarity_threshold",
  core_tools: "core_tools_text",
  core_tools_text: "core_tools_text",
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

export default function MCPToolSearchSettings({ accessToken }: MCPToolSearchSettingsProps) {
  const { t } = useTranslation();
  const { data, isLoading, isError, error } = useMCPToolSearchSettings();
  const { mutateAsync: updateSettingsAsync } = useUpdateMCPToolSearchSettings();
  const form = useZodForm(toolSearchSchema, {
    mode: "onTouched",
    defaultValues: DEFAULT_FORM_VALUES,
  });
  const [saved, setSaved] = useState(false);
  const [embeddingModels, setEmbeddingModels] = useState<ModelGroup[]>([]);
  const [loadingModels, setLoadingModels] = useState(true);
  const storedValues = data?.values;
  const lastValuesKeyRef = useRef<string | null>(null);

  useEffect(() => {
    if (!accessToken) return;
    fetchAvailableModels(accessToken)
      .then((models) => setEmbeddingModels(models.filter((model) => model.mode === "embedding")))
      .catch((fetchError) => console.error("Error fetching embedding models:", fetchError))
      .finally(() => setLoadingModels(false));
  }, [accessToken]);

  useEffect(() => {
    if (!storedValues) return;
    const nextKey = JSON.stringify(storedValues);
    if (nextKey === lastValuesKeyRef.current) return;
    lastValuesKeyRef.current = nextKey;
    if (!form.formState.isDirty) {
      form.reset(storedValuesToForm(storedValues));
    }
  }, [storedValues, form]);

  useEffect(() => {
    const subscription = form.watch((_values, { type }) => {
      if (type === "change") {
        setSaved(false);
      }
    });
    return () => subscription.unsubscribe();
  }, [form]);

  const { isSubmitting, onSubmit: handleSubmit } = useFormSubmitLock(form, async (formValues: ToolSearchFormValues) => {
    setSaved(false);
    form.clearErrors("root");
    try {
      await updateSettingsAsync(formToPayload(formValues));
      if (JSON.stringify(form.getValues()) === JSON.stringify(formValues)) {
        form.reset(formValues);
        setSaved(true);
      } else {
        form.reset(formValues, { keepValues: true });
      }
    } catch (saveError) {
      applyServerErrors(saveError, form, {
        fieldMap: SERVER_FIELD_MAP,
        fallbackMessage: parseErrorMessage(saveError),
      });
    }
  });

  if (!accessToken) {
    return (
      <div className="p-6 text-center text-muted-foreground">{t("mcpServers.toolSearchSettings.loginRequired")}</div>
    );
  }

  if (isLoading) {
    return (
      <div className="flex flex-col gap-3">
        <Skeleton className="h-4 w-2/5" />
        <Skeleton className="h-4 w-full" />
        <Skeleton className="h-4 w-3/5" />
      </div>
    );
  }

  if (isError) {
    return (
      <Alert variant="error" className="mb-6">
        <AlertTitle>{t("mcpServers.toolSearchSettings.loadError.title")}</AlertTitle>
        {error instanceof Error && <AlertDescription>{error.message}</AlertDescription>}
      </Alert>
    );
  }

  return (
    <div className="w-full">
      <Alert variant="info" className="mb-6">
        <Info />
        <AlertTitle>{t("mcpServers.toolSearchSettings.intro.title")}</AlertTitle>
        <AlertDescription>
          <Trans i18nKey="mcpServers.toolSearchSettings.intro.description" components={{ code: <code /> }} />
        </AlertDescription>
      </Alert>

      <TooltipProvider>
        <form onSubmit={handleSubmit} noValidate>
          <Card className="mb-4">
            <CardHeader className="border-b">
              <CardTitle>{t("mcpServers.toolSearchSettings.ranking.title")}</CardTitle>
            </CardHeader>
            <CardContent>
              <FieldGroup>
                <FormField
                  control={form.control}
                  name="embedding_model"
                  label={labelWithHint(
                    t("mcpServers.toolSearchSettings.fields.embeddingModel.label"),
                    t("mcpServers.toolSearchSettings.fields.embeddingModel.hint"),
                  )}
                >
                  {({
                    ref,
                    value,
                    onChange,
                    onBlur,
                    id,
                    "aria-invalid": ariaInvalid,
                    "aria-describedby": ariaDescribedBy,
                  }) => (
                    <SearchSelect
                      ref={ref}
                      inputId={id}
                      options={embeddingModels.map((model) => ({ label: model.model_group, value: model.model_group }))}
                      value={value}
                      onValueChange={onChange}
                      onBlur={onBlur}
                      allowClear
                      placeholder={
                        loadingModels
                          ? t("mcpServers.toolSearchSettings.fields.embeddingModel.loadingPlaceholder")
                          : t("mcpServers.toolSearchSettings.fields.embeddingModel.placeholder")
                      }
                      emptyText={
                        loadingModels
                          ? t("mcpServers.toolSearchSettings.fields.embeddingModel.loadingEmpty")
                          : t("mcpServers.toolSearchSettings.fields.embeddingModel.empty")
                      }
                      aria-invalid={ariaInvalid}
                      aria-describedby={ariaDescribedBy}
                      disabled={loadingModels}
                    />
                  )}
                </FormField>

                <FormField
                  control={form.control}
                  name="top_k"
                  label={labelWithHint(
                    t("mcpServers.toolSearchSettings.fields.topK.label"),
                    t("mcpServers.toolSearchSettings.fields.topK.hint"),
                  )}
                >
                  {({
                    ref,
                    value,
                    onChange,
                    onBlur,
                    id,
                    "aria-invalid": ariaInvalid,
                    "aria-describedby": ariaDescribedBy,
                  }) => (
                    <Input
                      id={id}
                      ref={ref}
                      type="number"
                      min={TOP_K_MIN}
                      max={TOP_K_MAX}
                      value={value}
                      aria-invalid={ariaInvalid}
                      aria-describedby={ariaDescribedBy}
                      onChange={(event) => onChange(event.target.valueAsNumber)}
                      onBlur={() => {
                        onChange(Number.isNaN(value) ? DEFAULT_FORM_VALUES.top_k : clampTopK(value));
                        onBlur();
                      }}
                    />
                  )}
                </FormField>

                <FormField
                  control={form.control}
                  name="similarity_threshold"
                  label={labelWithHint(
                    t("mcpServers.toolSearchSettings.fields.similarityThreshold.label"),
                    t("mcpServers.toolSearchSettings.fields.similarityThreshold.hint"),
                  )}
                >
                  {({ value, onChange, id, "aria-invalid": ariaInvalid, "aria-describedby": ariaDescribedBy }) => (
                    <div className="w-full">
                      <Slider
                        id={id}
                        min={0}
                        max={1}
                        step={0.05}
                        value={[value]}
                        aria-invalid={ariaInvalid}
                        aria-describedby={ariaDescribedBy}
                        onValueChange={(next) => onChange(Array.isArray(next) ? next[0] : next)}
                      />
                      <div className="relative mt-2 h-4 text-xs text-muted-foreground">
                        {SIMILARITY_THRESHOLD_MARKS.map((mark) => (
                          <span key={mark} className="absolute -translate-x-1/2" style={{ left: `${mark * 100}%` }}>
                            {mark.toFixed(1)}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </FormField>
              </FieldGroup>
            </CardContent>
          </Card>

          <Card className="mb-4">
            <CardHeader className="border-b">
              <CardTitle>{t("mcpServers.toolSearchSettings.coreTools.title")}</CardTitle>
            </CardHeader>
            <CardContent>
              <FieldGroup>
                <FormField
                  control={form.control}
                  name="core_tools_text"
                  label={labelWithHint(
                    t("mcpServers.toolSearchSettings.fields.coreTools.label"),
                    t("mcpServers.toolSearchSettings.fields.coreTools.hint"),
                  )}
                >
                  {({
                    ref,
                    value,
                    onChange,
                    onBlur,
                    id,
                    "aria-invalid": ariaInvalid,
                    "aria-describedby": ariaDescribedBy,
                  }) => (
                    <Textarea
                      id={id}
                      ref={ref}
                      value={value}
                      placeholder={codeSamples.mcpServers.toolSearchToolNames}
                      aria-invalid={ariaInvalid}
                      aria-describedby={ariaDescribedBy}
                      onChange={(event) => onChange(event.target.value)}
                      onBlur={onBlur}
                    />
                  )}
                </FormField>
              </FieldGroup>
            </CardContent>
          </Card>

          <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mb-4" />

          <FormFooter
            submitLabel={t("mcpServers.toolSearchSettings.save")}
            submittingLabel={t("mcpServers.toolSearchSettings.saving")}
            isSubmitting={isSubmitting}
            savedMessage={saved ? t("mcpServers.toolSearchSettings.saved") : undefined}
          />
        </form>
      </TooltipProvider>
    </div>
  );
}
