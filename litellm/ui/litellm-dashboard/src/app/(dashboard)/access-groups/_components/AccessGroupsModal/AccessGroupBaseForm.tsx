"use client";

import { BotIcon, DatabaseIcon, InfoIcon, LayersIcon, ServerIcon, SparklesIcon } from "lucide-react";
import type { UseFormReturn } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { z } from "zod";

import { useAgents } from "@/app/(dashboard)/hooks/agents/useAgents";
import { useMCPServers } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import MCPToolPermissions from "@/components/mcp_server_management/MCPToolPermissions";
import { ModelSelect } from "@/components/ModelSelect/ModelSelect";
import { FieldGroup } from "@/components/ui/field";
import { FormField } from "@/components/shared/form/FormField";
import { MultiSelect } from "@/components/shared/MultiSelect";
import SkillSelector from "@/components/skills/SkillSelector";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import VectorStoreSelector from "@/components/vector_store_management/VectorStoreSelector";
import i18n from "@/i18n/i18n";

export const accessGroupFormSchema = z.object({
  name: z.string().refine((value) => value.trim() !== "", { error: () => i18n.t("accessGroups.form.name.required") }),
  description: z.string(),
  modelIds: z.array(z.string()),
  mcpServerIds: z.array(z.string()),
  mcpToolPermissions: z.record(z.string(), z.array(z.string())),
  agentIds: z.array(z.string()),
  skillNames: z.array(z.string()),
  vectorStoreIds: z.array(z.string()),
});

export type AccessGroupFormValues = z.output<typeof accessGroupFormSchema>;

export const GENERAL_TAB = "general";
export const MODELS_TAB = "models";
export const MCP_SERVERS_TAB = "mcp-servers";
export const AGENTS_TAB = "agents";
export const SKILLS_TAB = "skills";
export const VECTOR_STORES_TAB = "vector-stores";

interface AccessGroupBaseFormProps {
  form: UseFormReturn<AccessGroupFormValues>;
  isNameDisabled?: boolean;
  activeTab: string;
  onTabChange: (tab: string) => void;
  initialServerIds?: readonly string[];
}

export function AccessGroupMCPToolPermissions({
  selectedServers,
  toolPermissions,
  onChange,
  preserveUnrestrictedServers,
}: {
  selectedServers: string[];
  toolPermissions: Record<string, string[]>;
  onChange: (next: Record<string, string[]>) => void;
  preserveUnrestrictedServers?: readonly string[];
}) {
  const { accessToken } = useAuthorized();

  if (selectedServers.length === 0) {
    return null;
  }

  return (
    <div className="pt-4">
      <MCPToolPermissions
        accessToken={accessToken ?? ""}
        selectedServers={selectedServers}
        toolPermissions={toolPermissions}
        onChange={onChange}
        preserveUnrestrictedServers={preserveUnrestrictedServers}
      />
    </div>
  );
}

export function AccessGroupBaseForm({
  form,
  isNameDisabled = false,
  activeTab,
  onTabChange,
  initialServerIds,
}: AccessGroupBaseFormProps) {
  const { t } = useTranslation();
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

  return (
    <Tabs value={activeTab} onValueChange={onTabChange}>
      <TabsList className="w-full flex-wrap group-data-horizontal/tabs:h-auto">
        <TabsTrigger value={GENERAL_TAB}>
          <InfoIcon size={16} />
          {t("accessGroups.form.tabs.general")}
        </TabsTrigger>
        <TabsTrigger value={MODELS_TAB}>
          <LayersIcon size={16} />
          {t("accessGroups.form.tabs.models")}
        </TabsTrigger>
        <TabsTrigger value={MCP_SERVERS_TAB}>
          <ServerIcon size={16} />
          {t("accessGroups.form.tabs.mcpServers")}
        </TabsTrigger>
        <TabsTrigger value={AGENTS_TAB}>
          <BotIcon size={16} />
          {t("accessGroups.form.tabs.agents")}
        </TabsTrigger>
        <TabsTrigger value={SKILLS_TAB}>
          <SparklesIcon size={16} />
          {t("accessGroups.form.tabs.skills")}
        </TabsTrigger>
        <TabsTrigger value={VECTOR_STORES_TAB}>
          <DatabaseIcon size={16} />
          {t("accessGroups.form.tabs.vectorStores")}
        </TabsTrigger>
      </TabsList>

      <TabsContent value={GENERAL_TAB} className="pt-4">
        <FieldGroup>
          <FormField control={form.control} name="name" label={t("accessGroups.form.name.label")} required>
            {({ ref, ...field }) => (
              <Input
                {...field}
                ref={ref}
                placeholder={t("accessGroups.form.name.placeholder")}
                disabled={isNameDisabled}
              />
            )}
          </FormField>
          <FormField control={form.control} name="description" label={t("accessGroups.form.description.label")}>
            {({ ref, ...field }) => (
              <Textarea {...field} ref={ref} rows={4} placeholder={t("accessGroups.form.description.placeholder")} />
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
          preserveUnrestrictedServers={initialServerIds}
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
  );
}
