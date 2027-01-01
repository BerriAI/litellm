"use client";

import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Save } from "lucide-react";

import { toast } from "@/lib/toast";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import type { components } from "@/lib/http/schema";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { ProjectResponse } from "@/app/(dashboard)/hooks/projects/useProjects";
import { useUpdateProject, ProjectUpdateParams } from "@/app/(dashboard)/hooks/projects/useUpdateProject";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { isProxyAdminRole } from "@/utils/roles";
import { ProjectBaseForm } from "./ProjectBaseForm";
import { projectFormSchema, type ProjectFormValues, type ProjectSubmitValues } from "./projectFormSchema";
import { buildProjectUpdateParams, withStoredBatchEnqueuedTokenLimit } from "./projectFormUtils";

interface EditProjectModalProps {
  isOpen: boolean;
  project: ProjectResponse;
  onClose: () => void;
  onSuccess?: () => void;
}

type ProjectMetadata = NonNullable<components["schemas"]["UpdateProjectRequest"]["metadata"]>;

const INTERNAL_METADATA_KEYS = new Set([
  "model_rpm_limit",
  "model_tpm_limit",
  "model_itpm_limit",
  "model_otpm_limit",
  "model_batch_enqueued_token_limit",
  "guardrails",
]);

const PROJECT_SERVER_FIELD_MAP: Record<string, keyof ProjectFormValues> = {
  project_alias: "project_alias",
  team_id: "team_id",
  description: "description",
  models: "models",
  max_budget: "max_budget",
  blocked: "isBlocked",
  guardrails: "guardrails",
  model_rpm_limit: "modelLimits",
  model_tpm_limit: "modelLimits",
  model_itpm_limit: "modelLimits",
  model_otpm_limit: "modelLimits",
  metadata: "metadata",
};

const ADVANCED_PROJECT_FIELDS: readonly (keyof ProjectFormValues)[] = [
  "isBlocked",
  "guardrails",
  "modelLimits",
  "metadata",
];

export const toFormValues = (project: ProjectResponse): ProjectFormValues => {
  const metadataObj: ProjectMetadata = project.metadata ?? {};
  const rpmLimits = (metadataObj.model_rpm_limit ?? {}) as Record<string, number>;
  const tpmLimits = (metadataObj.model_tpm_limit ?? {}) as Record<string, number>;
  const itpmLimits = (metadataObj.model_itpm_limit ?? {}) as Record<string, number>;
  const otpmLimits = (metadataObj.model_otpm_limit ?? {}) as Record<string, number>;
  const batchEnqueuedTokenLimits = (metadataObj.model_batch_enqueued_token_limit ?? {}) as Record<string, number>;
  const guardrails = (Array.isArray(metadataObj.guardrails) ? metadataObj.guardrails : []) as string[];

  const modelLimits = Array.from(
    new Set([
      ...Object.keys(rpmLimits),
      ...Object.keys(tpmLimits),
      ...Object.keys(itpmLimits),
      ...Object.keys(otpmLimits),
      ...Object.keys(batchEnqueuedTokenLimits),
    ]),
  ).map((model) => ({
    model,
    rpm: rpmLimits[model],
    tpm: tpmLimits[model],
    itpm: itpmLimits[model],
    otpm: otpmLimits[model],
    batchEnqueuedTokens: batchEnqueuedTokenLimits[model],
  }));

  const metadata = Object.entries(metadataObj)
    .filter(([key]) => !INTERNAL_METADATA_KEYS.has(key))
    .map(([key, value]) => ({ key, value: String(value) }));

  return {
    project_alias: project.project_alias ?? "",
    team_id: project.team_id ?? null,
    description: project.description ?? "",
    models: project.models ?? [],
    max_budget: project.litellm_budget_table?.max_budget ?? undefined,
    isBlocked: project.blocked,
    guardrails: guardrails.length > 0 ? guardrails : undefined,
    modelLimits: modelLimits.length > 0 ? modelLimits : undefined,
    metadata: metadata.length > 0 ? metadata : undefined,
  };
};

function EditProjectDialogContent({ isOpen, project, onClose, onSuccess }: EditProjectModalProps) {
  const { t } = useTranslation();
  const form = useZodForm(projectFormSchema, {
    defaultValues: toFormValues(project),
    mode: "onTouched",
  });
  const updateMutation = useUpdateProject();
  const { userRole } = useAuthorized();
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [advancedEverOpened, setAdvancedEverOpened] = useState(false);

  const handleAdvancedOpenChange = (open: boolean) => {
    setAdvancedOpen(open);
    if (open) setAdvancedEverOpened(true);
  };

  const resetForm = () => {
    form.reset(toFormValues(project));
    setAdvancedOpen(false);
    setAdvancedEverOpened(false);
  };

  const openAdvancedIfErrored = (fields: readonly (keyof ProjectFormValues)[]) => {
    if (fields.some((name) => ADVANCED_PROJECT_FIELDS.includes(name))) {
      handleAdvancedOpenChange(true);
    }
  };

  const { isSubmitting, onSubmit } = useFormSubmitLock(
    form,
    async (values) => {
      form.clearErrors("root.serverError");
      const submitted: ProjectSubmitValues = advancedEverOpened
        ? values
        : { ...values, guardrails: undefined, modelLimits: undefined, metadata: undefined };

      const built = buildProjectUpdateParams(submitted, project.litellm_budget_table?.max_budget);
      const storedBatchLimitKept =
        built.metadata !== undefined && !isProxyAdminRole(userRole ?? "")
          ? { metadata: withStoredBatchEnqueuedTokenLimit(built.metadata, project.metadata) }
          : {};
      const params: ProjectUpdateParams = { ...built, ...storedBatchLimitKept, team_id: submitted.team_id };

      try {
        await updateMutation.mutateAsync({ projectId: project.project_id, params });
        toast.success(t("projects.editModal.toast.updated"));
        onSuccess?.();
        resetForm();
        onClose();
      } catch (error) {
        const result = applyServerErrors(error, form, {
          fallbackMessage: t("projects.editModal.toast.failed"),
          fieldMap: PROJECT_SERVER_FIELD_MAP,
        });
        openAdvancedIfErrored(result.mappedFields as (keyof ProjectFormValues)[]);
      }
    },
    (errors) => {
      if (ADVANCED_PROJECT_FIELDS.some((name) => Boolean(errors[name]))) {
        handleAdvancedOpenChange(true);
      }
    },
  );

  const handleCancel = () => {
    if (isSubmitting) return;
    resetForm();
    onClose();
  };

  return (
    <FormDialog
      open={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
      onReset={resetForm}
      isSubmitting={isSubmitting}
      title={t("projects.editModal.title")}
      titleClassName="text-lg"
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[720px]"
    >
      <form onSubmit={onSubmit} noValidate>
        <ProjectBaseForm form={form} advancedOpen={advancedOpen} onAdvancedOpenChange={handleAdvancedOpenChange} />

        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

        <FormFooter
          isSubmitting={isSubmitting}
          cancelLabel={t("projects.editModal.cancel")}
          onCancel={handleCancel}
          submitLabel={t("projects.editModal.submit")}
          submitIcon={<Save />}
          bordered
        />
      </form>
    </FormDialog>
  );
}

export function EditProjectModal(props: EditProjectModalProps) {
  if (!props.isOpen) return null;
  return <EditProjectDialogContent key={props.project.project_id} {...props} />;
}
