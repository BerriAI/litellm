"use client";

import { useMCPSemanticFilterSettings } from "@/app/(dashboard)/hooks/mcpSemanticFilterSettings/useMCPSemanticFilterSettings";
import { useUpdateMCPSemanticFilterSettings } from "@/app/(dashboard)/hooks/mcpSemanticFilterSettings/useUpdateMCPSemanticFilterSettings";
import { Skeleton } from "@/components/ui/skeleton";
import { CircleHelp, Info } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import { parseErrorMessage } from "@/components/shared/errorUtils";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchAvailableModels, ModelGroup } from "@/components/llm_calls/fetch_models";
import { FieldGroup } from "@/components/ui/field";
import { SearchSelect } from "@/components/shared/SearchSelect";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import {
  DEFAULT_FORM_VALUES,
  TOP_K_MAX,
  TOP_K_MIN,
  clampTopK,
  formToPayload,
  parseTopK,
  storedValuesToForm,
  type StoredValues,
} from "./mapper";
import MCPSemanticFilterTestPanel from "./MCPSemanticFilterTestPanel";
import { mcpSemanticFilterSchema, type MCPSemanticFilterFormValues } from "./schema";
import { getCurlCommand, runSemanticFilterTest, TestResult } from "./semanticFilterTestUtils";

interface MCPSemanticFilterSettingsProps {
  accessToken: string | null;
}

interface MCPSemanticFilterFieldSchema {
  properties?: { enabled?: { description?: string } };
}

const NO_STORED_VALUES: StoredValues = {};

const SERVER_FIELD_MAP: Record<string, keyof MCPSemanticFilterFormValues> = {
  enabled: "enabled",
  embedding_model: "embedding_model",
  top_k: "top_k",
  similarity_threshold: "similarity_threshold",
};

const SIMILARITY_THRESHOLD_MARKS = [
  { value: 0, label: "0.0" },
  { value: 0.3, label: "0.3" },
  { value: 0.5, label: "0.5" },
  { value: 0.7, label: "0.7" },
  { value: 1, label: "1.0" },
];

const labelWithHint = (label: string, hint: string): React.ReactNode => (
  <>
    {label}
    <Tooltip>
      <TooltipTrigger render={<CircleHelp className="size-3.5 shrink-0 cursor-help text-muted-foreground" />} />
      <TooltipContent>{hint}</TooltipContent>
    </Tooltip>
  </>
);

export default function MCPSemanticFilterSettings({ accessToken }: MCPSemanticFilterSettingsProps) {
  const { t } = useTranslation();
  const { data, isLoading, isError, error } = useMCPSemanticFilterSettings();
  const { mutateAsync: updateSettingsAsync } = useUpdateMCPSemanticFilterSettings(accessToken || "");
  const form = useZodForm(mcpSemanticFilterSchema, {
    mode: "onTouched",
    defaultValues: DEFAULT_FORM_VALUES,
  });
  const [saved, setSaved] = useState(false);
  const [embeddingModels, setEmbeddingModels] = useState<ModelGroup[]>([]);
  const [loadingModels, setLoadingModels] = useState(true);
  const lastValuesKeyRef = useRef<string | null>(null);

  // Test section state
  const [testQuery, setTestQuery] = useState("");
  const [testModel, setTestModel] = useState<string | null>("gpt-4o");
  const [testResult, setTestResult] = useState<TestResult | null>(null);
  const [testError, setTestError] = useState<string | null>(null);
  const [isTesting, setIsTesting] = useState(false);

  const schema: MCPSemanticFilterFieldSchema | undefined = data?.field_schema as
    | MCPSemanticFilterFieldSchema
    | undefined;
  const values: StoredValues = (data?.values as StoredValues | undefined) ?? NO_STORED_VALUES;

  useEffect(() => {
    const loadEmbeddingModels = async () => {
      if (!accessToken) return;
      try {
        setLoadingModels(true);
        const models = await fetchAvailableModels(accessToken);
        const embeddingOnly = models.filter((model) => model.mode === "embedding");
        setEmbeddingModels(embeddingOnly);
      } catch (fetchError) {
        console.error("Error fetching embedding models:", fetchError);
      } finally {
        setLoadingModels(false);
      }
    };

    loadEmbeddingModels();
  }, [accessToken]);

  useEffect(() => {
    if (!data?.values) return;
    const nextKey = JSON.stringify(values);
    if (nextKey === lastValuesKeyRef.current) return;
    lastValuesKeyRef.current = nextKey;
    if (!form.formState.isDirty) {
      form.reset(storedValuesToForm(values));
    }
  }, [data?.values, values, form]);

  useEffect(() => {
    const subscription = form.watch((_values, { type }) => {
      if (type === "change") {
        setSaved(false);
      }
    });
    return () => subscription.unsubscribe();
  }, [form]);

  const { isSubmitting, onSubmit: handleSubmit } = useFormSubmitLock(
    form,
    async (formValues: MCPSemanticFilterFormValues) => {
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
    },
  );

  const handleTest = async () => {
    if (!accessToken) {
      return;
    }

    await runSemanticFilterTest(
      {
        accessToken,
        testModel,
        testQuery,
        setIsTesting,
        setTestResult,
        setTestError,
      },
      t,
    );
  };

  if (!accessToken) {
    return (
      <div className="p-6 text-center text-muted-foreground">
        {t("mcpServers.semanticFilterSettings.loginRequired")}
      </div>
    );
  }

  return (
    <div className="w-full">
      {isLoading ? (
        <div className="flex flex-col gap-3">
          <Skeleton className="h-4 w-2/5" />
          <Skeleton className="h-4 w-full" />
          <Skeleton className="h-4 w-full" />
          <Skeleton className="h-4 w-3/5" />
        </div>
      ) : isError ? (
        <Alert variant="error" className="mb-6">
          <AlertTitle>{t("mcpServers.semanticFilterSettings.loadError.title")}</AlertTitle>
          {error instanceof Error && <AlertDescription>{error.message}</AlertDescription>}
        </Alert>
      ) : (
        <>
          <Alert variant="info" className="mb-6">
            <Info />
            <AlertTitle>{t("mcpServers.semanticFilterSettings.intro.title")}</AlertTitle>
            <AlertDescription>{t("mcpServers.semanticFilterSettings.intro.description")}</AlertDescription>
          </Alert>

          <div className="grid grid-cols-1 gap-x-6 lg:grid-cols-2">
            {/* Left Column - Settings */}
            <div>
              <TooltipProvider>
                <form onSubmit={handleSubmit} noValidate>
                  <Card className="mb-4">
                    <CardContent>
                      <FieldGroup>
                        <FormField
                          control={form.control}
                          name="enabled"
                          label={labelWithHint(
                            t("mcpServers.semanticFilterSettings.fields.enabled.label"),
                            t("mcpServers.semanticFilterSettings.fields.enabled.hint"),
                          )}
                          description={schema?.properties?.enabled?.description}
                        >
                          {({
                            value,
                            onChange,
                            onBlur,
                            id,
                            "aria-invalid": ariaInvalid,
                            "aria-describedby": ariaDescribedBy,
                          }) => (
                            <Switch
                              id={id}
                              checked={value}
                              onCheckedChange={onChange}
                              onBlur={onBlur}
                              aria-invalid={ariaInvalid}
                              aria-describedby={ariaDescribedBy}
                            />
                          )}
                        </FormField>
                      </FieldGroup>
                    </CardContent>
                  </Card>

                  <Card className="mb-4">
                    <CardHeader className="border-b">
                      <CardTitle>{t("mcpServers.semanticFilterSettings.configuration.title")}</CardTitle>
                    </CardHeader>
                    <CardContent>
                      <FieldGroup>
                        <FormField
                          control={form.control}
                          name="embedding_model"
                          label={labelWithHint(
                            t("mcpServers.semanticFilterSettings.fields.embeddingModel.label"),
                            t("mcpServers.semanticFilterSettings.fields.embeddingModel.hint"),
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
                              options={embeddingModels.map((model) => ({
                                label: model.model_group,
                                value: model.model_group,
                              }))}
                              value={value}
                              onValueChange={onChange}
                              onBlur={onBlur}
                              allowClear={false}
                              placeholder={
                                loadingModels
                                  ? t("mcpServers.semanticFilterSettings.fields.embeddingModel.loadingPlaceholder")
                                  : t("mcpServers.semanticFilterSettings.fields.embeddingModel.placeholder")
                              }
                              emptyText={
                                loadingModels
                                  ? t("mcpServers.semanticFilterSettings.fields.embeddingModel.loadingEmpty")
                                  : t("mcpServers.semanticFilterSettings.fields.embeddingModel.empty")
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
                            t("mcpServers.semanticFilterSettings.fields.topK.label"),
                            t("mcpServers.semanticFilterSettings.fields.topK.hint"),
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
                              value={value ?? ""}
                              aria-invalid={ariaInvalid}
                              aria-describedby={ariaDescribedBy}
                              onChange={(event) => onChange(parseTopK(event.target.value, event.target.valueAsNumber))}
                              onBlur={() => {
                                onChange(clampTopK(value));
                                onBlur();
                              }}
                            />
                          )}
                        </FormField>

                        <FormField
                          control={form.control}
                          name="similarity_threshold"
                          label={labelWithHint(
                            t("mcpServers.semanticFilterSettings.fields.similarityThreshold.label"),
                            t("mcpServers.semanticFilterSettings.fields.similarityThreshold.hint"),
                          )}
                        >
                          {({
                            value,
                            onChange,
                            id,
                            "aria-invalid": ariaInvalid,
                            "aria-describedby": ariaDescribedBy,
                          }) => (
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
                                  <span
                                    key={mark.value}
                                    className="absolute -translate-x-1/2"
                                    style={{ left: `${mark.value * 100}%` }}
                                  >
                                    {mark.label}
                                  </span>
                                ))}
                              </div>
                            </div>
                          )}
                        </FormField>
                      </FieldGroup>
                    </CardContent>
                  </Card>

                  <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mb-4" />

                  <FormFooter
                    submitLabel={t("mcpServers.semanticFilterSettings.save")}
                    submittingLabel={t("mcpServers.semanticFilterSettings.saving")}
                    isSubmitting={isSubmitting}
                    savedMessage={saved ? t("mcpServers.semanticFilterSettings.saved") : undefined}
                  />
                </form>
              </TooltipProvider>
            </div>

            {/* Right Column - Test Configuration */}
            <div>
              <MCPSemanticFilterTestPanel
                accessToken={accessToken}
                testQuery={testQuery}
                setTestQuery={setTestQuery}
                testModel={testModel}
                setTestModel={setTestModel}
                isTesting={isTesting}
                onTest={handleTest}
                filterEnabled={!!values.enabled}
                testResult={testResult}
                testError={testError}
                curlCommand={getCurlCommand(testModel, testQuery)}
              />
            </div>
          </div>
        </>
      )}
    </div>
  );
}
