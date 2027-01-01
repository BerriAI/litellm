"use client";

import React, { useState } from "react";
import { useFormState } from "react-hook-form";
import { useTranslation } from "react-i18next";

import { toast } from "@/lib/toast";
import { useZodForm } from "@/lib/forms/useZodForm";
import { Button } from "@/components/ui/button";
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
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";

interface AccessGroupEditModalProps {
  visible: boolean;
  accessGroup: AccessGroupResponse;
  onCancel: () => void;
  onSuccess?: () => void;
}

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

function AccessGroupEditForm({ accessGroup, onCancel, onSuccess }: Omit<AccessGroupEditModalProps, "visible">) {
  const { t } = useTranslation();
  const form = useZodForm(accessGroupFormSchema, { defaultValues: toFormValues(accessGroup) });
  form.register("mcpToolPermissions");
  const { dirtyFields } = useFormState({ control: form.control });
  const editMutation = useEditAccessGroup();
  const [activeTab, setActiveTab] = useState(GENERAL_TAB);
  const [visitedTabs, setVisitedTabs] = useState<ReadonlySet<string>>(new Set([GENERAL_TAB]));

  const handleTabChange = (tab: string) => {
    setActiveTab(tab);
    setVisitedTabs((previous) => new Set([...previous, tab]));
  };

  const handleOk = form.handleSubmit(
    (values) => {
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

      editMutation.mutate(
        { accessGroupId: accessGroup.access_group_id, params },
        {
          onSuccess: () => {
            toast.success(t("accessGroups.edit.success"));
            onSuccess?.();
            onCancel();
          },
        },
      );
    },
    () => setActiveTab(GENERAL_TAB),
  );

  return (
    <form onSubmit={(event) => event.preventDefault()}>
      <AccessGroupBaseForm
        form={form}
        activeTab={activeTab}
        onTabChange={handleTabChange}
        initialServerIds={grantedMcpServerIds(accessGroup.access_mcp_server_ids ?? [])}
      />

      <div className="mt-6 flex justify-end gap-2">
        <Button type="button" variant="outline" onClick={onCancel} disabled={editMutation.isPending}>
          {t("accessGroups.edit.cancel")}
        </Button>
        <Button type="button" onClick={() => void handleOk()} disabled={editMutation.isPending}>
          {t("accessGroups.edit.save")}
        </Button>
      </div>
    </form>
  );
}

export function AccessGroupEditModal({ visible, accessGroup, onCancel, onSuccess }: AccessGroupEditModalProps) {
  const { t } = useTranslation();
  return (
    <Dialog open={visible} onOpenChange={(open) => !open && onCancel()}>
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[700px]">
        <DialogHeader>
          <DialogTitle>{t("accessGroups.edit.title")}</DialogTitle>
        </DialogHeader>
        <AccessGroupEditForm
          key={accessGroup.access_group_id}
          accessGroup={accessGroup}
          onCancel={onCancel}
          onSuccess={onSuccess}
        />
      </DialogContent>
    </Dialog>
  );
}
