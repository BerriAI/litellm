"use client";

import React, { useState } from "react";
import { useFormState } from "react-hook-form";
import { useTranslation } from "react-i18next";

import { toast } from "@/lib/toast";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { useEditAccessGroup, AccessGroupUpdateParams } from "@/app/(dashboard)/hooks/accessGroups/useEditAccessGroup";
import { AccessGroupResponse } from "@/app/(dashboard)/hooks/accessGroups/useAccessGroups";

import {
  AccessGroupBaseForm,
  accessGroupFormSchema,
  AGENTS_TAB,
  SKILLS_TAB,
  GENERAL_TAB,
  MCP_SERVERS_TAB,
  MODELS_TAB,
  VECTOR_STORES_TAB,
  type AccessGroupFormValues,
} from "./AccessGroupBaseForm";
import { grantedMcpServerIds, mcpServerIdsToStore } from "../mcpServerScope";

interface AccessGroupEditModalProps {
  visible: boolean;
  accessGroup: AccessGroupResponse;
  onCancel: () => void;
  onSuccess?: () => void;
}

const ACCESS_GROUP_SERVER_FIELD_MAP: Record<string, keyof AccessGroupFormValues> = {
  access_group_name: "name",
  description: "description",
  access_model_names: "modelIds",
  access_mcp_server_ids: "mcpServerIds",
  mcp_tool_permissions: "mcpToolPermissions",
  access_agent_ids: "agentIds",
  access_skill_names: "skillNames",
  access_vector_store_ids: "vectorStoreIds",
};

const ACCESS_GROUP_FIELD_TABS: readonly (readonly [keyof AccessGroupFormValues, string])[] = [
  ["name", GENERAL_TAB],
  ["description", GENERAL_TAB],
  ["modelIds", MODELS_TAB],
  ["mcpServerIds", MCP_SERVERS_TAB],
  ["mcpToolPermissions", MCP_SERVERS_TAB],
  ["agentIds", AGENTS_TAB],
  ["skillNames", SKILLS_TAB],
  ["vectorStoreIds", VECTOR_STORES_TAB],
];

const toFormValues = (accessGroup: AccessGroupResponse): AccessGroupFormValues => ({
  name: accessGroup.access_group_name,
  description: accessGroup.description ?? "",
  modelIds: accessGroup.access_model_names ?? [],
  mcpServerIds: grantedMcpServerIds(accessGroup.access_mcp_server_ids ?? []),
  mcpToolPermissions: accessGroup.mcp_tool_permissions ?? {},
  agentIds: accessGroup.access_agent_ids ?? [],
  skillNames: accessGroup.access_skill_names ?? [],
  vectorStoreIds: accessGroup.access_vector_store_ids ?? [],
});

function AccessGroupEditDialogContent({ visible, accessGroup, onCancel, onSuccess }: AccessGroupEditModalProps) {
  const { t } = useTranslation();
  const form = useZodForm(accessGroupFormSchema, {
    defaultValues: toFormValues(accessGroup),
    mode: "onTouched",
  });
  const { dirtyFields } = useFormState({ control: form.control });
  const editMutation = useEditAccessGroup();
  const [activeTab, setActiveTab] = useState(GENERAL_TAB);
  const [visitedTabs, setVisitedTabs] = useState<ReadonlySet<string>>(new Set([GENERAL_TAB]));

  const handleTabChange = (tab: string) => {
    setActiveTab(tab);
    setVisitedTabs((previous) => new Set([...previous, tab]));
  };

  const resetForm = () => {
    form.reset(toFormValues(accessGroup));
    setActiveTab(GENERAL_TAB);
    setVisitedTabs(new Set([GENERAL_TAB]));
  };

  const switchToFirstErroredTab = (fields: readonly (keyof AccessGroupFormValues)[]) => {
    const erroredEntry = ACCESS_GROUP_FIELD_TABS.find(([fieldName]) => fields.includes(fieldName));
    if (erroredEntry) {
      handleTabChange(erroredEntry[1]);
    }
  };

  const { isSubmitting, onSubmit } = useFormSubmitLock(
    form,
    async (values) => {
      form.clearErrors("root.serverError");
      const params: AccessGroupUpdateParams = {
        access_group_name: values.name,
        description: values.description,
        access_model_names: visitedTabs.has(MODELS_TAB) ? values.modelIds : undefined,
        access_mcp_server_ids: visitedTabs.has(MCP_SERVERS_TAB)
          ? mcpServerIdsToStore(accessGroup.access_mcp_server_ids ?? [], values.mcpServerIds)
          : undefined,
        ...(dirtyFields.mcpToolPermissions && { mcp_tool_permissions: values.mcpToolPermissions }),
        access_agent_ids: visitedTabs.has(AGENTS_TAB) ? values.agentIds : undefined,
        access_skill_names: visitedTabs.has(SKILLS_TAB) ? values.skillNames : undefined,
        access_vector_store_ids: visitedTabs.has(VECTOR_STORES_TAB) ? values.vectorStoreIds : undefined,
      };

      try {
        await editMutation.mutateAsync({ accessGroupId: accessGroup.access_group_id, params });
        toast.success(t("accessGroups.edit.success"));
        onSuccess?.();
        resetForm();
        onCancel();
      } catch (error) {
        const result = applyServerErrors(error, form, {
          fallbackMessage: t("accessGroups.edit.failed"),
          fieldMap: ACCESS_GROUP_SERVER_FIELD_MAP,
        });
        switchToFirstErroredTab(result.mappedFields as (keyof AccessGroupFormValues)[]);
      }
    },
    (errors) => {
      const erroredEntry = ACCESS_GROUP_FIELD_TABS.find(([fieldName]) => Boolean(errors[fieldName]));
      handleTabChange(erroredEntry ? erroredEntry[1] : GENERAL_TAB);
    },
  );

  const handleCancel = () => {
    if (isSubmitting) return;
    resetForm();
    onCancel();
  };

  return (
    <FormDialog
      open={visible}
      onOpenChange={(open) => {
        if (!open) onCancel();
      }}
      onReset={resetForm}
      isSubmitting={isSubmitting}
      title={t("accessGroups.edit.title")}
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[700px]"
    >
      <form onSubmit={onSubmit} noValidate>
        <AccessGroupBaseForm
          form={form}
          activeTab={activeTab}
          onTabChange={handleTabChange}
          initialServerIds={grantedMcpServerIds(accessGroup.access_mcp_server_ids ?? [])}
        />

        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

        <FormFooter
          isSubmitting={isSubmitting}
          cancelLabel={t("accessGroups.edit.cancel")}
          onCancel={handleCancel}
          submitLabel={t("accessGroups.edit.save")}
        />
      </form>
    </FormDialog>
  );
}

export function AccessGroupEditModal(props: AccessGroupEditModalProps) {
  if (!props.visible) return null;
  return <AccessGroupEditDialogContent key={props.accessGroup.access_group_id} {...props} />;
}
