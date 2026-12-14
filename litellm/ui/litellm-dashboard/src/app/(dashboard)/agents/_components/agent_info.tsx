import { displayTimestamp } from "@/i18n/displayDate";
import { AgentIdentityFields } from "./AgentIdentityFields";
import { AgentIdentityDetails } from "./AgentIdentityDetails";
import React, { useState, useEffect, useMemo } from "react";
import { cx } from "@/lib/cva.config";
import { useWatch } from "react-hook-form";
import { useZodForm } from "@/lib/forms/useZodForm";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Separator } from "@/components/ui/separator";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { TooltipProvider } from "@/components/ui/tooltip";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { extractProxyErrorMessage } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import { ArrowLeft } from "lucide-react";
import { useTranslation } from "react-i18next";
import {
  getAgentInfo,
  patchAgentCall,
  getAgentCreateMetadata,
  proposeAgentChangeCall,
  AgentCreateInfo,
  type ChangeRequest,
} from "@/components/networking";
import { Agent } from "@/components/agents/types";
import { KeyResponse, Team } from "@/components/key_team_helpers/key_list";
import { useKeys } from "@/app/(dashboard)/hooks/keys/useKeys";
import { useMCPServers } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import { useAccessGroups } from "@/app/(dashboard)/hooks/accessGroups/useAccessGroups";
import AccessGroupSelector from "@/components/common_components/AccessGroupSelector";
import KeyInfoView from "@/components/templates/key_info_view";
import MCPServerSelector from "@/components/mcp_server_management/MCPServerSelector";
import MCPToolPermissions from "@/components/mcp_server_management/MCPToolPermissions";
import AgentVirtualKeys from "./agent_virtual_keys";
import AgentKillSwitchDangerZone from "./AgentKillSwitchDangerZone";
import AgentFormFields from "./agent_form_fields";
import { KILL_SWITCH_PANEL_KEY } from "./kill_switch_config";
import ProposalTeamField from "./ProposalTeamField";
import DynamicAgentFormFields from "./dynamic_agent_form_fields";
import {
  AGENT_FORM_CONFIG,
  parseAccessGroupIdsForForm,
  parseAgentForForm,
  parseMcpPermissionsForForm,
} from "./agent_config";
import {
  AgentFormField,
  AgentFormProvider,
  AgentFormValues,
  AgentNumberInput,
  McpServerSelection,
  labelWithHint,
  useCollapsiblePanels,
} from "./AgentFormKit";
import AgentCostView from "./agent_cost_view";
import { detectAgentType, parseDynamicAgentForForm } from "./agent_type_utils";
import AgentCardDiscovery, { DiscoveredAgentCardSelection } from "./agent_card_discovery";
import { buildDiscoveryRequest } from "./agent_discovery_utils";
import { proposalChange, proposalDraft } from "./agent_change_requests";
import { mapAgentEdit, proposedCardEdits, proposedParamEdits } from "./mapper";
import { useAgentFormSchema } from "./schema";
import { useResetDetailState } from "@/hooks/useUrlTab";

interface AgentInfoViewProps {
  agentId: string;
  onClose: () => void;
  lastSaved?: Agent | null;
  onUpdated?: (saved: Agent) => void;
  accessToken: string | null;
  revision?: ChangeRequest;
  isAdmin: boolean;
  canPropose?: boolean;
  teams?: Team[];
  onProposed?: () => void;
}

const DetailList: React.FC<{ children: React.ReactNode; className?: string }> = ({ children, className }) => (
  <dl
    className={cx(
      "grid grid-cols-[minmax(0,14rem)_minmax(0,1fr)] overflow-hidden rounded-lg border border-border text-sm",
      className,
    )}
  >
    {children}
  </dl>
);

const DetailItem: React.FC<{ label: React.ReactNode; children: React.ReactNode }> = ({ label, children }) => (
  <>
    <dt className="border-b border-border bg-muted px-4 py-3 font-medium text-foreground last-of-type:border-b-0">
      {label}
    </dt>
    <dd className="border-b border-border px-4 py-3 break-words text-foreground last-of-type:border-b-0">{children}</dd>
  </>
);

const AgentInfoView: React.FC<AgentInfoViewProps> = ({
  agentId,
  onClose,
  lastSaved,
  onUpdated,
  accessToken,
  revision,
  isAdmin,
  canPropose = false,
  teams = [],
  onProposed,
}) => {
  const proposing = canPropose && !isAdmin;
  const { t, i18n: locale } = useTranslation();
  const resetDetailState = useResetDetailState();
  const [agent, setAgent] = useState<Agent | null>(null);
  const [selectedKey, setSelectedKey] = useState<KeyResponse | null>(null);
  const closeKey = () => {
    resetDetailState();
    setSelectedKey(null);
  };
  const { data: keysData, isLoading: keysLoading, refetch: refetchAgentKeys } = useKeys(1, 100, { agentID: agentId });
  const agentKeys = keysData?.keys ?? [];
  const [isLoading, setIsLoading] = useState(true);
  const [isEditing, setIsEditing] = useState(false);
  const [expectedVersion, setExpectedVersion] = useState<number>();
  const [activeTab, setActiveTab] = useState("overview");
  const [isSaving, setIsSaving] = useState(false);
  const { schema, registerRules } = useAgentFormSchema();
  const form = useZodForm(schema, { defaultValues: {} });
  const panels = useCollapsiblePanels([AGENT_FORM_CONFIG.basic.key], proposing ? [KILL_SWITCH_PANEL_KEY] : []);
  const [agentTypeMetadata, setAgentTypeMetadata] = useState<AgentCreateInfo[]>([]);
  const [detectedAgentType, setDetectedAgentType] = useState<string>("a2a");
  const [appliedDiscoveredSelection, setAppliedDiscoveredSelection] = useState<DiscoveredAgentCardSelection | null>(
    null,
  );

  useEffect(() => {
    const fetchMetadata = async () => {
      try {
        const metadata = await getAgentCreateMetadata();
        setAgentTypeMetadata(metadata);
      } catch (error) {
        console.error("Error fetching agent metadata:", error);
      }
    };
    fetchMetadata();
  }, []);

  useEffect(() => {
    fetchAgentInfo();
  }, [agentId, accessToken]);

  const fetchAgentInfo = async (saved?: Agent) => {
    if (!accessToken) return;

    setIsLoading(true);
    try {
      const fetched = saved ?? (await getAgentInfo(accessToken, agentId));
      const local = lastSaved?.agent_id === fetched.agent_id ? lastSaved : null;
      const newer =
        local?.updated_at && fetched.updated_at && Date.parse(local.updated_at) > Date.parse(fetched.updated_at);
      const unversioned = !saved && fetched.resourceVersion === undefined;
      const data = unversioned && newer && local ? local : fetched;
      setAgent(data);

      // Detect agent type
      const agentType = detectAgentType(data);
      setDetectedAgentType(agentType);

      // Parse form values based on agent type
      if (agentType === "a2a") {
        const values = parseAgentForForm(data);
        form.reset(isAdmin ? values : { ...values, skills: data.agent_card_params?.skills ?? [] });
      } else {
        const typeInfo = agentTypeMetadata.find((info) => info.agent_type === agentType);
        if (typeInfo) {
          form.reset({
            ...parseDynamicAgentForForm(data, typeInfo),
            ...parseMcpPermissionsForForm(data),
            ...parseAccessGroupIdsForForm(data),
          });
        } else {
          form.reset(parseAgentForForm(data));
        }
      }
    } catch (error) {
      console.error("Error fetching agent info:", error);
      toast.error(t("agents.info.toasts.loadFailed"));
    } finally {
      setIsLoading(false);
    }
  };

  // Re-parse form when metadata is loaded
  useEffect(() => {
    if (agent && agentTypeMetadata.length > 0) {
      const agentType = detectAgentType(agent);
      if (agentType !== "a2a") {
        const typeInfo = agentTypeMetadata.find((info) => info.agent_type === agentType);
        if (typeInfo) {
          form.reset({
            ...parseDynamicAgentForForm(agent, typeInfo),
            ...parseMcpPermissionsForForm(agent),
            ...parseAccessGroupIdsForForm(agent),
          });
        }
      }
    }
  }, [agentTypeMetadata, agent]);

  const selectedAgentTypeInfo = agentTypeMetadata.find((info) => info.agent_type === detectedAgentType);
  const watchedFormValues = useWatch({ control: form.control });
  const mcpSelection = useWatch({ control: form.control, name: "allowed_mcp_servers_and_groups" });
  const mcpToolPermissions = useWatch({ control: form.control, name: "mcp_tool_permissions" });
  const { data: mcpServers = [] } = useMCPServers();
  const { data: accessGroups = [] } = useAccessGroups();

  const mcpServerLabel = (serverId: string) => {
    const server = mcpServers.find((s) => s.server_id === serverId);
    return server?.server_name ? `${server.server_name} (${serverId})` : serverId;
  };

  const accessGroupLabel = (accessGroupId: string) => {
    const group = accessGroups.find((g) => g.access_group_id === accessGroupId);
    return group ? `${group.access_group_name} (${accessGroupId})` : accessGroupId;
  };

  const discoveryRequest = useMemo(
    () => buildDiscoveryRequest(detectedAgentType, watchedFormValues || {}, selectedAgentTypeInfo),
    [watchedFormValues, selectedAgentTypeInfo, detectedAgentType],
  );

  const handleApplyDiscoveredCard = (selection: DiscoveredAgentCardSelection | null) => {
    setAppliedDiscoveredSelection(selection);
    if (!selection) return;
    const { selected_card } = selection;
    const skills = (selected_card.skills ?? []).map((s) => ({
      id: s.id ?? "",
      name: s.name ?? "",
      description: s.description ?? "",
      tags: s.tags ?? [],
      examples: s.examples ?? [],
    }));

    const urlCredentialKeys = (selectedAgentTypeInfo?.credential_fields ?? [])
      .map((f) => f.key)
      .filter((key) => /(^|_)(url|api_base|endpoint)$/i.test(key));

    const fieldsToSet: AgentFormValues = {
      name: selected_card.name ?? undefined,
      description: selected_card.description ?? undefined,
      url: selection.upstream_url,
      streaming: Boolean(selected_card.capabilities?.streaming),
      skills,
      iconUrl: selected_card.iconUrl ?? undefined,
      documentationUrl: selected_card.documentationUrl ?? undefined,
      ...Object.fromEntries(urlCredentialKeys.map((key) => [key, selection.upstream_url])),
    };

    for (const [key, value] of Object.entries(fieldsToSet)) {
      form.setValue(key, value);
    }
  };

  const usesDynamicFields = detectedAgentType !== "a2a" && selectedAgentTypeInfo !== undefined;
  const settingsFieldsReady = detectedAgentType === "a2a" || usesDynamicFields;
  const canEditSettings = isAdmin || (proposing && settingsFieldsReady);

  const handleUpdate = async (submitted: AgentFormValues) => {
    if (!accessToken || !agent) return;

    setIsSaving(true);
    try {
      const editOptions = {
        dynamicInfo: usesDynamicFields ? selectedAgentTypeInfo : undefined,
        mountedPanels: panels.mountedPanels,
        appliedDiscoveredSelection,
        isDirty: (name: string) => form.getFieldState(name).isDirty,
      };
      if (proposing) {
        const cardEdits = proposedCardEdits(submitted, (name) => {
          const editable = !usesDynamicFields || name === "description";
          return hasCard && editable && editOptions.isDirty(name);
        });
        if (expectedVersion === undefined && Object.hasOwn(cardEdits, "skills")) {
          toast.error(t("agents.info.toasts.missingSkillVersion"));
          return;
        }
        const change = proposalChange(
          {
            agent_name: submitted.agent_name,
            agent_card_params: cardEdits,
            ...(!usesDynamicFields && { litellm_params: proposedParamEdits(submitted, editOptions.isDirty) }),
          },
          agent,
        );
        if (Object.keys(change).length === 0) {
          toast.info(t("agents.info.toasts.noProposalChanges"));
          return;
        }
        const proposal = {
          resourceId: agentId,
          change,
          teamId: submitted.team_id,
          expectedVersion,
        };
        await proposeAgentChangeCall(accessToken, proposal);
        toast.success(t("agents.info.toasts.proposed"));
        form.reset();
        setIsEditing(false);
        onProposed?.();
        return;
      }
      const payload = mapAgentEdit(submitted, agent, editOptions);
      if (typeof payload === "string") {
        toast.error(t(payload));
        return;
      }
      const saved = await patchAgentCall(accessToken, agentId, payload);
      onUpdated?.(saved);
      toast.success(t("agents.info.toasts.updated"));
      setIsEditing(false);
      await fetchAgentInfo(saved);
    } catch (error) {
      console.error("Error updating agent:", error);
      if (proposing) {
        toast.error(t("agents.info.toasts.proposeFailed"), { description: extractProxyErrorMessage(error) });
      } else {
        toast.error(t("agents.info.toasts.updateFailed"));
      }
    } finally {
      setIsSaving(false);
    }
  };

  if (isLoading) {
    return (
      <div className="p-4">
        <div className="flex justify-center items-center h-64">
          <UiLoadingSpinner className="size-8 text-primary" />
        </div>
      </div>
    );
  }

  if (!agent) {
    return (
      <div className="p-4">
        <div className="text-center">{t("agents.info.notFound")}</div>
        <Button onClick={onClose} className="mt-4">
          {t("agents.info.backToList")}
        </Button>
      </div>
    );
  }

  // Format date helper function
  const formatDate = (dateString?: string | null) => {
    if (!dateString) return "-";
    const date = new Date(dateString);
    return displayTimestamp(date, locale.language);
  };

  const rateLimitField = (name: keyof AgentFormValues & string, label: string) => (
    <AgentFormField name={name} label={label}>
      {({ value, onChange, ref, ...control }) => (
        <AgentNumberInput
          {...control}
          value={value}
          onChange={onChange}
          inputRef={ref}
          min={0}
          placeholder={t("agents.info.unlimited")}
        />
      )}
    </AgentFormField>
  );

  const previousName = revision?.live_config?.agent_name;
  const renamed = previousName != null && previousName !== agent.agent_name;
  const changedSinceReview =
    revision &&
    (agent.resourceVersion === undefined
      ? agent.updated_at && Date.parse(agent.updated_at) > Date.parse(revision.created_at)
      : agent.resourceVersion !== revision.made_from);
  const revisionChanged = revision?.out_of_date || renamed || changedSinceReview;

  const startEditing = () => {
    setAppliedDiscoveredSelection(null);
    setExpectedVersion(revision && !revisionChanged ? revision.made_from : agent.resourceVersion);
    if (proposing && revision) {
      const draft = revisionChanged
        ? proposalDraft({ ...revision, out_of_date: true })
        : proposalDraft(revision, agent);
      form.reset({ ...form.getValues(), ...draft }, { keepDefaultValues: true });
    }
    setIsEditing(true);
  };

  const cancelEditing = () => {
    setAppliedDiscoveredSelection(null);
    setIsEditing(false);
    fetchAgentInfo();
  };

  const hasCard = Object.keys(agent.agent_card_params ?? {}).length > 0;
  const showRevisionUrlHint = revision && hasCard && !usesDynamicFields;
  const cardFields = hasCard ? "nameAndDescription" : "name";

  if (selectedKey) {
    return (
      <KeyInfoView
        keyId={selectedKey.token}
        keyData={selectedKey}
        onClose={closeKey}
        onDelete={() => {
          closeKey();
          refetchAgentKeys();
        }}
        teams={null}
        backButtonText={t("agents.info.backToAgent")}
      />
    );
  }

  return (
    <div className="p-4">
      <div>
        <Button variant="ghost" onClick={onClose} className="mb-4">
          <ArrowLeft className="size-4" />
          {t("agents.info.backToAgents")}
        </Button>
        <h1 className="text-2xl font-semibold">{agent.agent_name || t("agents.info.unnamed")}</h1>
        <p className="text-sm text-muted-foreground font-mono">{agent.agent_id}</p>
      </div>

      <Tabs value={activeTab} onValueChange={setActiveTab}>
        <TabsList variant="line" className="mb-4 h-auto w-full justify-start rounded-none border-b p-0">
          <TabsTrigger value="overview" className="flex-none rounded-none px-4 py-2">
            {t("agents.info.tabs.overview")}
          </TabsTrigger>
          {canEditSettings && (
            <TabsTrigger value="settings" className="flex-none rounded-none px-4 py-2">
              {t("agents.info.tabs.settings")}
            </TabsTrigger>
          )}
        </TabsList>

        <div>
          {/* Overview Panel */}
          <TabsContent value="overview" keepMounted>
            <AgentIdentityDetails
              agentId={agentId}
              identity={agent.identity}
              accessToken={accessToken}
              isAdmin={isAdmin}
            />
            <DetailList>
              <DetailItem label={t("agents.info.details.agentId")}>{agent.agent_id}</DetailItem>
              <DetailItem label={t("agents.info.details.agentName")}>{agent.agent_name}</DetailItem>
              <DetailItem label={t("agents.info.details.displayName")}>
                {agent.agent_card_params?.name || "-"}
              </DetailItem>
              <DetailItem label={t("agents.info.details.description")}>
                {agent.agent_card_params?.description || "-"}
              </DetailItem>
              <DetailItem label={t("agents.info.details.url")}>{agent.agent_card_params?.url || "-"}</DetailItem>
              <DetailItem label={t("agents.info.details.version")}>
                {agent.agent_card_params?.version || "-"}
              </DetailItem>
              <DetailItem label={t("agents.info.details.protocolVersion")}>
                {agent.agent_card_params?.protocolVersion || "-"}
              </DetailItem>
              <DetailItem label={t("agents.info.details.streaming")}>
                {agent.agent_card_params?.capabilities?.streaming ? t("agents.info.yes") : t("agents.info.no")}
              </DetailItem>
              {agent.agent_card_params?.capabilities?.pushNotifications && (
                <DetailItem label={t("agents.info.details.pushNotifications")}>{t("agents.info.yes")}</DetailItem>
              )}
              {agent.agent_card_params?.capabilities?.stateTransitionHistory && (
                <DetailItem label={t("agents.info.details.stateTransitionHistory")}>{t("agents.info.yes")}</DetailItem>
              )}
              <DetailItem label={t("agents.info.details.skills")}>
                {t("agents.info.skillsConfigured", { count: agent.agent_card_params?.skills?.length || 0 })}
              </DetailItem>
              {agent.litellm_params?.model && (
                <DetailItem label={t("agents.info.details.model")}>{agent.litellm_params.model}</DetailItem>
              )}
              {agent.litellm_params?.make_public !== undefined && (
                <DetailItem label={t("agents.info.details.makePublic")}>
                  {agent.litellm_params.make_public ? t("agents.info.yes") : t("agents.info.no")}
                </DetailItem>
              )}
              {agent.agent_card_params?.iconUrl && (
                <DetailItem label={t("agents.info.details.iconUrl")}>{agent.agent_card_params.iconUrl}</DetailItem>
              )}
              {agent.agent_card_params?.documentationUrl && (
                <DetailItem label={t("agents.info.details.documentationUrl")}>
                  {agent.agent_card_params.documentationUrl}
                </DetailItem>
              )}
              <DetailItem label={t("agents.info.details.tpmLimit")}>
                {agent.tpm_limit ?? t("agents.info.unlimited")}
              </DetailItem>
              <DetailItem label={t("agents.info.details.rpmLimit")}>
                {agent.rpm_limit ?? t("agents.info.unlimited")}
              </DetailItem>
              <DetailItem label={t("agents.info.details.sessionTpmLimit")}>
                {agent.session_tpm_limit ?? t("agents.info.unlimited")}
              </DetailItem>
              <DetailItem label={t("agents.info.details.sessionRpmLimit")}>
                {agent.session_rpm_limit ?? t("agents.info.unlimited")}
              </DetailItem>
              <DetailItem label={t("agents.info.details.accessGroups")}>
                {agent.access_group_ids?.length ? (
                  <div className="space-y-1">
                    {agent.access_group_ids.map((accessGroupId) => (
                      <div key={accessGroupId}>{accessGroupLabel(accessGroupId)}</div>
                    ))}
                  </div>
                ) : (
                  t("agents.info.none")
                )}
              </DetailItem>
              <DetailItem label={t("agents.info.details.createdAt")}>{formatDate(agent.created_at)}</DetailItem>
              <DetailItem label={t("agents.info.details.updatedAt")}>{formatDate(agent.updated_at)}</DetailItem>
            </DetailList>

            <AgentVirtualKeys
              keys={agentKeys}
              isLoading={keysLoading}
              onKeyClick={(key) => {
                resetDetailState();
                setSelectedKey(key);
              }}
            />

            {agent.object_permission &&
              (agent.object_permission.mcp_servers?.length ||
                agent.object_permission.mcp_access_groups?.length ||
                agent.object_permission.mcp_toolsets?.length ||
                (agent.object_permission.mcp_tool_permissions &&
                  Object.keys(agent.object_permission.mcp_tool_permissions).length > 0)) && (
                <div style={{ marginTop: 24 }}>
                  <h3 className="text-lg font-medium">{t("agents.info.mcpPermissions.title")}</h3>
                  <DetailList className="mt-4">
                    {agent.object_permission.mcp_servers && agent.object_permission.mcp_servers.length > 0 && (
                      <DetailItem label={t("agents.info.mcpPermissions.servers")}>
                        <div className="space-y-1">
                          {agent.object_permission.mcp_servers.map((serverId) => (
                            <div key={serverId}>{mcpServerLabel(serverId)}</div>
                          ))}
                        </div>
                      </DetailItem>
                    )}
                    {agent.object_permission.mcp_access_groups &&
                      agent.object_permission.mcp_access_groups.length > 0 && (
                        <DetailItem label={t("agents.info.mcpPermissions.accessGroups")}>
                          {agent.object_permission.mcp_access_groups.join(", ")}
                        </DetailItem>
                      )}
                    {agent.object_permission.mcp_toolsets && agent.object_permission.mcp_toolsets.length > 0 && (
                      <DetailItem label={t("agents.info.mcpPermissions.toolsets")}>
                        {agent.object_permission.mcp_toolsets.join(", ")}
                      </DetailItem>
                    )}
                    {agent.object_permission.mcp_tool_permissions &&
                      Object.keys(agent.object_permission.mcp_tool_permissions).length > 0 && (
                        <DetailItem label={t("agents.info.mcpPermissions.toolsPerServer")}>
                          <div className="space-y-1">
                            {Object.entries(agent.object_permission.mcp_tool_permissions).map(([serverId, tools]) => (
                              <div key={serverId}>
                                <span className="font-medium">{mcpServerLabel(serverId)}:</span>{" "}
                                {Array.isArray(tools) ? tools.join(", ") : String(tools)}
                              </div>
                            ))}
                          </div>
                        </DetailItem>
                      )}
                  </DetailList>
                </div>
              )}

            <AgentCostView agent={agent} />

            {agent.agent_card_params?.skills && agent.agent_card_params.skills.length > 0 && (
              <div style={{ marginTop: 24 }}>
                <h3 className="text-lg font-medium">{t("agents.info.skillsSection.title")}</h3>
                <DetailList className="mt-4">
                  {agent.agent_card_params.skills.map((skill, index) => (
                    <DetailItem
                      label={skill.name || t("agents.info.skillsSection.fallbackName", { number: index + 1 })}
                      key={index}
                    >
                      <div>
                        <div>
                          <strong>{t("agents.info.skillsSection.id")}</strong> {skill.id}
                        </div>
                        <div>
                          <strong>{t("agents.info.skillsSection.description")}</strong> {skill.description}
                        </div>
                        <div>
                          <strong>{t("agents.info.skillsSection.tags")}</strong>{" "}
                          {Array.isArray(skill.tags) ? skill.tags.join(", ") : skill.tags}
                        </div>
                        {skill.examples && skill.examples.length > 0 && (
                          <div>
                            <strong>{t("agents.info.skillsSection.examples")}</strong>{" "}
                            {Array.isArray(skill.examples) ? skill.examples.join(", ") : skill.examples}
                          </div>
                        )}
                      </div>
                    </DetailItem>
                  ))}
                </DetailList>
              </div>
            )}

            <AgentKillSwitchDangerZone
              agentId={agent.agent_id}
              agentName={agent.agent_name}
              killSwitch={agent.kill_switch}
              accessToken={accessToken}
              isAdmin={isAdmin}
            />
          </TabsContent>

          {canEditSettings && (
            <TabsContent value="settings" keepMounted>
              <Card className="block p-6">
                <div className="flex justify-between items-center mb-4">
                  <h3 className="text-lg font-medium">{t("agents.info.settings.title")}</h3>
                  {!isEditing && <Button onClick={startEditing}>{t("agents.info.settings.edit")}</Button>}
                </div>

                {isEditing ? (
                  <TooltipProvider>
                    <AgentFormProvider form={form} registerRules={registerRules}>
                      <form onSubmit={form.handleSubmit(handleUpdate)}>
                        {proposing && (
                          <>
                            <p className="mb-4 text-sm text-muted-foreground">
                              {usesDynamicFields
                                ? t("agents.info.settings.proposeHintProvider", {
                                    type: selectedAgentTypeInfo?.agent_type_display_name,
                                  })
                                : t("agents.info.settings.proposeHint")}
                            </p>
                            {showRevisionUrlHint && (
                              <p className="mb-4 text-sm text-muted-foreground">
                                {t("agents.info.settings.revisionUrlHint")}
                              </p>
                            )}
                            {revisionChanged && (
                              <p className="mb-4 text-sm text-warning">{t("agents.info.settings.staleRevision")}</p>
                            )}
                            <FieldGroup className="mb-4">
                              <ProposalTeamField teams={teams} />
                            </FieldGroup>
                          </>
                        )}
                        <FieldGroup className="mb-4">
                          <Field>
                            <FieldLabel htmlFor="agent-id">{t("agents.info.settings.agentId")}</FieldLabel>
                            <Input id="agent-id" value={agent.agent_id} disabled readOnly />
                          </Field>
                        </FieldGroup>

                        {usesDynamicFields && selectedAgentTypeInfo ? (
                          <DynamicAgentFormFields
                            agentTypeInfo={selectedAgentTypeInfo}
                            panels={panels}
                            proposalFields={proposing ? cardFields : undefined}
                          />
                        ) : (
                          <AgentFormFields
                            showAgentName={true}
                            panels={panels}
                            proposalMode={proposing ? "edit" : undefined}
                            visiblePanels={
                              proposing && !hasCard
                                ? [AGENT_FORM_CONFIG.cost.key, AGENT_FORM_CONFIG.litellm.key]
                                : undefined
                            }
                          />
                        )}

                        {!proposing && <AgentIdentityFields accessToken={accessToken} />}

                        {discoveryRequest && !proposing && (
                          <div className="mt-4">
                            <AgentCardDiscovery
                              accessToken={accessToken}
                              onApply={handleApplyDiscoveredCard}
                              discoveryRequest={discoveryRequest}
                              savedAgentCard={agent.agent_card_params ?? null}
                            />
                          </div>
                        )}

                        {!proposing && (
                          <>
                            <Separator className="my-6" />
                            <h3 className="text-lg font-medium mb-4">{t("agents.info.settings.rateLimits")}</h3>
                            <div className="grid grid-cols-2 gap-4">
                              {rateLimitField("tpm_limit", t("agents.info.settings.tpmLimit"))}
                              {rateLimitField("rpm_limit", t("agents.info.settings.rpmLimit"))}
                            </div>
                            <div className="mt-4 grid grid-cols-2 gap-4">
                              {rateLimitField("session_tpm_limit", t("agents.info.settings.sessionTpmLimit"))}
                              {rateLimitField("session_rpm_limit", t("agents.info.settings.sessionRpmLimit"))}
                            </div>

                            <Separator className="my-6" />
                            <h3 className="text-lg font-medium mb-4">{t("agents.info.settings.accessGroups.title")}</h3>
                            <FieldGroup>
                              <AgentFormField
                                name="access_group_ids"
                                label={labelWithHint(
                                  t("agents.info.settings.accessGroups.label"),
                                  t("agents.info.settings.accessGroups.hint"),
                                )}
                              >
                                {({ value, onChange }) => (
                                  <AccessGroupSelector
                                    value={Array.isArray(value) ? (value as string[]) : []}
                                    onChange={onChange}
                                    placeholder={t("agents.info.settings.accessGroups.placeholder")}
                                  />
                                )}
                              </AgentFormField>
                            </FieldGroup>

                            <Separator className="my-6" />
                            <h3 className="text-lg font-medium mb-4">{t("agents.info.settings.mcpServers.title")}</h3>
                            <FieldGroup>
                              <AgentFormField
                                name="allowed_mcp_servers_and_groups"
                                label={labelWithHint(
                                  t("agents.info.settings.mcpServers.label"),
                                  t("agents.info.settings.mcpServers.hint"),
                                )}
                              >
                                {({ value, onChange }) => (
                                  <MCPServerSelector
                                    onChange={onChange}
                                    value={{
                                      servers: (value as McpServerSelection | undefined)?.servers ?? [],
                                      accessGroups: (value as McpServerSelection | undefined)?.accessGroups ?? [],
                                      toolsets: (value as McpServerSelection | undefined)?.toolsets ?? [],
                                    }}
                                    accessToken={accessToken ?? ""}
                                    placeholder={t("agents.info.settings.mcpServers.placeholder")}
                                  />
                                )}
                              </AgentFormField>
                            </FieldGroup>
                            <div className="mt-4">
                              <MCPToolPermissions
                                accessToken={accessToken ?? ""}
                                selectedServers={mcpSelection?.servers ?? []}
                                toolPermissions={mcpToolPermissions ?? {}}
                                onChange={(toolPerms: Record<string, string[]>) =>
                                  form.setValue("mcp_tool_permissions", toolPerms)
                                }
                              />
                            </div>
                          </>
                        )}

                        <div className="mt-6 flex justify-end gap-2">
                          <Button type="button" variant="outline" onClick={cancelEditing}>
                            {t("agents.info.settings.cancel")}
                          </Button>
                          <Button type="submit" disabled={isSaving} aria-busy={isSaving}>
                            {isSaving && <UiLoadingSpinner className="size-4" />}
                            {t(proposing ? "agents.info.settings.propose" : "agents.info.settings.save")}
                          </Button>
                        </div>
                      </form>
                    </AgentFormProvider>
                  </TooltipProvider>
                ) : (
                  <p>{t("agents.info.settings.editHint")}</p>
                )}
              </Card>
            </TabsContent>
          )}
        </div>
      </Tabs>
    </div>
  );
};

export default AgentInfoView;
