"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { BotIcon, DatabaseIcon, InfoIcon, LayersIcon, ServerIcon, SparklesIcon } from "lucide-react";
import * as React from "react";
import { useTranslation } from "react-i18next";

import { accessGroupKeys, type AccessGroupResponse } from "@/app/(dashboard)/hooks/accessGroups/useAccessGroups";
import { useAgents } from "@/app/(dashboard)/hooks/agents/useAgents";
import { useMCPServers } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { ModelSelect } from "@/components/ModelSelect/ModelSelect";
import { toast } from "@/lib/toast";
import { FieldGroup } from "@/components/ui/field";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { MultiSelect } from "@/components/shared/MultiSelect";
import SkillSelector from "@/components/skills/SkillSelector";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import VectorStoreSelector from "@/components/vector_store_management/VectorStoreSelector";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { fetchClient } from "@/lib/http/api";

import { AccessGroupMCPToolPermissions } from "../AccessGroupsModal/AccessGroupBaseForm";
import { buildAccessGroupCreateBody, emptyAccessGroupFormValues, type AccessGroupCreateBody } from "./mapper";
import { accessGroupCreateSchema, type AccessGroupCreateFormValues } from "./schema";

const GENERAL_TAB = "general";
const MODELS_TAB = "models";
const MCP_SERVERS_TAB = "mcp-servers";
const AGENTS_TAB = "agents";
const SKILLS_TAB = "skills";
const VECTOR_STORES_TAB = "vector-stores";

const ACCESS_GROUP_SERVER_FIELD_MAP: Record<string, keyof AccessGroupCreateFormValues> = {
  access_group_name: "name",
  description: "description",
  access_model_names: "modelIds",
  access_mcp_server_ids: "mcpServerIds",
  mcp_tool_permissions: "mcpToolPermissions",
  access_agent_ids: "agentIds",
  access_skill_names: "skillNames",
  access_vector_store_ids: "vectorStoreIds",
};

const ACCESS_GROUP_FIELD_TABS: readonly (readonly [keyof AccessGroupCreateFormValues, string])[] = [
  ["name", GENERAL_TAB],
  ["description", GENERAL_TAB],
  ["modelIds", MODELS_TAB],
  ["mcpServerIds", MCP_SERVERS_TAB],
  ["mcpToolPermissions", MCP_SERVERS_TAB],
  ["agentIds", AGENTS_TAB],
  ["skillNames", SKILLS_TAB],
  ["vectorStoreIds", VECTOR_STORES_TAB],
];

const defaultCreateAccessGroup = async (body: AccessGroupCreateBody): Promise<AccessGroupResponse | undefined> => {
  const { data } = await fetchClient.POST("/v1/access_group", { body });
  return data;
};

interface AccessGroupCreateDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  createAccessGroup?: (body: AccessGroupCreateBody) => Promise<AccessGroupResponse | undefined>;
}

export const AccessGroupCreateDialog = ({
  open,
  onOpenChange,
  createAccessGroup = defaultCreateAccessGroup,
}: AccessGroupCreateDialogProps) => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const form = useZodForm(accessGroupCreateSchema, {
    defaultValues: emptyAccessGroupFormValues,
    mode: "onTouched",
  });
  const [activeTab, setActiveTab] = React.useState(GENERAL_TAB);

  const { accessToken } = useAuthorized();
  const { data: agentsData } = useAgents();
  const { data: mcpServersData } = useMCPServers();

  const mcpServerOptions = (mcpServersData ?? []).map((server) => ({
    value: server.server_id,
    label: server.server_name ?? server.server_id,
  }));
  const agentOptions = (agentsData?.agents ?? []).map((agent) => ({
    value: agent.agent_id,
    label: agent.agent_name,
  }));

  const resetForm = () => {
    form.reset(emptyAccessGroupFormValues);
    setActiveTab(GENERAL_TAB);
  };

  const switchToFirstErroredTab = (fields: readonly (keyof AccessGroupCreateFormValues)[]) => {
    const erroredEntry = ACCESS_GROUP_FIELD_TABS.find(([fieldName]) => fields.includes(fieldName));
    if (erroredEntry) {
      setActiveTab(erroredEntry[1]);
    }
  };

  const mutation = useMutation({
    mutationFn: (body: AccessGroupCreateBody) => createAccessGroup(body),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: accessGroupKeys.all });
    },
  });

  const { isSubmitting, onSubmit } = useFormSubmitLock(
    form,
    async (values) => {
      form.clearErrors("root.serverError");
      try {
        await mutation.mutateAsync(buildAccessGroupCreateBody(values));
        toast.success(t("accessGroups.create.success"));
        resetForm();
        onOpenChange(false);
      } catch (error) {
        const result = applyServerErrors(error, form, {
          fallbackMessage: t("accessGroups.create.failed"),
          fieldMap: ACCESS_GROUP_SERVER_FIELD_MAP,
        });
        switchToFirstErroredTab(result.mappedFields as (keyof AccessGroupCreateFormValues)[]);
      }
    },
    (errors) => {
      const erroredEntry = ACCESS_GROUP_FIELD_TABS.find(([fieldName]) => Boolean(errors[fieldName]));
      setActiveTab(erroredEntry ? erroredEntry[1] : GENERAL_TAB);
    },
  );

  const handleCancel = () => {
    if (isSubmitting) return;
    resetForm();
    onOpenChange(false);
  };

  return (
    <FormDialog
      open={open}
      onOpenChange={onOpenChange}
      onReset={resetForm}
      isSubmitting={isSubmitting}
      title={t("accessGroups.create.title")}
      contentClassName="max-h-[90vh] overflow-y-auto sm:max-w-[700px]"
    >
      <form onSubmit={onSubmit} noValidate>
        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsList className="w-full flex-wrap group-data-horizontal/tabs:h-auto">
            <TabsTrigger value={GENERAL_TAB}>
              <InfoIcon />
              {t("accessGroups.form.tabs.general")}
            </TabsTrigger>
            <TabsTrigger value={MODELS_TAB}>
              <LayersIcon />
              {t("accessGroups.form.tabs.models")}
            </TabsTrigger>
            <TabsTrigger value={MCP_SERVERS_TAB}>
              <ServerIcon />
              {t("accessGroups.form.tabs.mcpServers")}
            </TabsTrigger>
            <TabsTrigger value={AGENTS_TAB}>
              <BotIcon />
              {t("accessGroups.form.tabs.agents")}
            </TabsTrigger>
            <TabsTrigger value={SKILLS_TAB}>
              <SparklesIcon />
              {t("accessGroups.form.tabs.skills")}
            </TabsTrigger>
            <TabsTrigger value={VECTOR_STORES_TAB}>
              <DatabaseIcon />
              {t("accessGroups.form.tabs.vectorStores")}
            </TabsTrigger>
          </TabsList>

          <TabsContent value={GENERAL_TAB} className="pt-4">
            <FieldGroup>
              <FormField control={form.control} name="name" label={t("accessGroups.form.name.label")} required>
                {({ ref, ...field }) => (
                  <Input {...field} ref={ref} placeholder={t("accessGroups.form.name.placeholder")} />
                )}
              </FormField>
              <FormField control={form.control} name="description" label={t("accessGroups.form.description.label")}>
                {({ ref, ...field }) => (
                  <Textarea
                    {...field}
                    ref={ref}
                    rows={4}
                    placeholder={t("accessGroups.form.description.placeholder")}
                  />
                )}
              </FormField>
            </FieldGroup>
          </TabsContent>

          <TabsContent value={MODELS_TAB} className="pt-4">
            <FormField control={form.control} name="modelIds" label={t("accessGroups.form.models.label")}>
              {(field) => <ModelSelect context="global" value={field.value} onChange={field.onChange} />}
            </FormField>
          </TabsContent>

          <TabsContent value={MCP_SERVERS_TAB} className="pt-4">
            <FormField control={form.control} name="mcpServerIds" label={t("accessGroups.form.mcpServers.label")}>
              {({ id, value, onChange }) => (
                <MultiSelect
                  id={id}
                  value={value}
                  onValueChange={onChange}
                  options={mcpServerOptions}
                  placeholder={t("accessGroups.form.mcpServers.placeholder")}
                />
              )}
            </FormField>
            <AccessGroupMCPToolPermissions
              selectedServers={form.watch("mcpServerIds")}
              toolPermissions={form.watch("mcpToolPermissions")}
              onChange={(next) => form.setValue("mcpToolPermissions", next, { shouldDirty: true })}
            />
          </TabsContent>

          <TabsContent value={AGENTS_TAB} className="pt-4">
            <FormField control={form.control} name="agentIds" label={t("accessGroups.form.agents.label")}>
              {({ id, value, onChange }) => (
                <MultiSelect
                  id={id}
                  value={value}
                  onValueChange={onChange}
                  options={agentOptions}
                  placeholder={t("accessGroups.form.agents.placeholder")}
                />
              )}
            </FormField>
          </TabsContent>

          <TabsContent value={SKILLS_TAB} className="pt-4">
            <FormField
              control={form.control}
              name="skillNames"
              label={t("accessGroups.form.skills.label")}
              description={t("accessGroups.form.skills.description")}
            >
              {({ value, onChange }) => (
                <SkillSelector
                  onChange={onChange}
                  value={value}
                  accessToken={accessToken || ""}
                  placeholder={t("accessGroups.form.skills.placeholder")}
                />
              )}
            </FormField>
          </TabsContent>

          <TabsContent value={VECTOR_STORES_TAB} className="pt-4">
            <FormField
              control={form.control}
              name="vectorStoreIds"
              label={t("accessGroups.form.vectorStores.label")}
              description={t("accessGroups.form.vectorStores.description")}
            >
              {({ id, value, onChange, "aria-describedby": describedBy }) => (
                <VectorStoreSelector
                  id={id}
                  aria-describedby={describedBy}
                  onChange={onChange}
                  value={value}
                  accessToken={accessToken || ""}
                  placeholder={t("accessGroups.form.vectorStores.placeholder")}
                />
              )}
            </FormField>
          </TabsContent>
        </Tabs>

        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

        <FormFooter
          isSubmitting={isSubmitting}
          cancelLabel={t("accessGroups.create.cancel")}
          onCancel={handleCancel}
          submitLabel={t("accessGroups.create.submit")}
          submittingLabel={t("accessGroups.create.submitting")}
        />
      </form>
    </FormDialog>
  );
};
