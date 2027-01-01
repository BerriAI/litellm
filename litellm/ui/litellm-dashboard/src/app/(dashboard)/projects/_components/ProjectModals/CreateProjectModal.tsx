"use client";

import { useState } from "react";
import { useTranslation } from "react-i18next";
import { FolderPlus } from "lucide-react";

import { toast } from "@/lib/toast";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { useCreateProject, ProjectCreateParams } from "@/app/(dashboard)/hooks/projects/useCreateProject";
import { ProjectBaseForm } from "./ProjectBaseForm";
import { emptyProjectFormValues, projectFormSchema, type ProjectFormValues } from "./projectFormSchema";
import { buildProjectCreateParams } from "./projectFormUtils";

interface CreateProjectModalProps {
  isOpen: boolean;
  onClose: () => void;
}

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

export function CreateProjectModal({ isOpen, onClose }: CreateProjectModalProps) {
  const { t } = useTranslation();
  const form = useZodForm(projectFormSchema, {
    defaultValues: emptyProjectFormValues,
    mode: "onTouched",
  });
  const createMutation = useCreateProject();
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const resetForm = () => {
    form.reset(emptyProjectFormValues);
    setAdvancedOpen(false);
  };

  const openAdvancedIfErrored = (fields: readonly (keyof ProjectFormValues)[]) => {
    if (fields.some((name) => ADVANCED_PROJECT_FIELDS.includes(name))) {
      setAdvancedOpen(true);
    }
  };

  const { isSubmitting, onSubmit } = useFormSubmitLock(
    form,
    async (values) => {
      form.clearErrors("root.serverError");
      const params: ProjectCreateParams = {
        ...buildProjectCreateParams(values),
        team_id: values.team_id,
      };
      try {
        await createMutation.mutateAsync(params);
        toast.success(t("projects.createModal.toast.created"));
        resetForm();
        onClose();
      } catch (error) {
        const result = applyServerErrors(error, form, {
          fallbackMessage: t("projects.createModal.toast.failed"),
          fieldMap: PROJECT_SERVER_FIELD_MAP,
        });
        openAdvancedIfErrored(result.mappedFields as (keyof ProjectFormValues)[]);
      }
    },
    (errors) => {
      if (ADVANCED_PROJECT_FIELDS.some((name) => Boolean(errors[name]))) {
        setAdvancedOpen(true);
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
      title={t("projects.createModal.title")}
      titleClassName="text-lg"
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[720px]"
    >
      <form onSubmit={onSubmit} noValidate>
        <ProjectBaseForm form={form} advancedOpen={advancedOpen} onAdvancedOpenChange={setAdvancedOpen} />

        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

        <FormFooter
          isSubmitting={isSubmitting}
          cancelLabel={t("projects.createModal.cancel")}
          onCancel={handleCancel}
          submitLabel={t("projects.createModal.submit")}
          submitIcon={<FolderPlus />}
          bordered
        />
      </form>
    </FormDialog>
  );
}
