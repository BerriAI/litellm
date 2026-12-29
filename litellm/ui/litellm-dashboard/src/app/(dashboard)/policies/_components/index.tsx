import React, { useState, useEffect, useCallback } from "react";
import { useSearchParams } from "next/navigation";
import { Trans, useTranslation } from "react-i18next";
import { Alert, AlertDescription, AlertTitle, AlertAction } from "@/components/shared/Alert";
import { Button } from "@/components/ui/button";
import { TabsContent } from "@/components/ui/tabs";
import { PageContent, PageTabs, PageTabsBar, PageTabsTrigger } from "@/components/shared/Page";
import { PageHeader, PageHeaderControls, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";

import { toast } from "@/lib/toast";
import { Info, ScrollText, TriangleAlert, X } from "lucide-react";
import { isAdminRole } from "@/utils/roles";
import PolicyTable from "./PolicyTable";
import PolicyInfoView from "./policy_info";
import AddPolicyForm from "./add_policy_form";
import { FlowBuilderPage } from "./pipeline_flow_builder";
import AttachmentTable from "./AttachmentTable";
import AddAttachmentForm from "./add_attachment_form";
import PolicyTestPanel from "./policy_test_panel";
import PolicyTemplates from "./policy_templates";
import GuardrailSelectionModal from "./guardrail_selection_modal";
import TemplateParameterModal from "./template_parameter_modal";
import AiSuggestionModal from "./ai_suggestion_modal";
import { useDeletePolicyAttachment } from "@/hooks/policies/useDeletePolicyAttachment";
import {
  getPoliciesList,
  deletePolicyCall,
  getPolicyAttachmentsList,
  getGuardrailsList,
  getPolicyInfo,
  createPolicyCall,
  updatePolicyCall,
  createPolicyAttachmentCall,
  createGuardrailCall,
  enrichPolicyTemplate,
} from "@/components/networking";
import { Policy, PolicyAttachment } from "@/components/policies/types";
import { Guardrail } from "@/components/guardrails/types";
import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import AgentPoliciesView from "@/components/AgentPolicies/AgentPoliciesView";
import useCan from "@/app/(dashboard)/hooks/useCan";

interface DismissibleAlertProps {
  title: string;
  icon: React.ReactNode;
  children?: React.ReactNode;
}

const DismissibleAlert: React.FC<DismissibleAlertProps> = ({ title, icon, children }) => {
  const { t } = useTranslation();
  const [isDismissed, setIsDismissed] = useState(false);

  if (isDismissed) return null;

  return (
    <Alert className="mb-6">
      {icon}
      <AlertTitle>{title}</AlertTitle>
      {children && <AlertDescription>{children}</AlertDescription>}
      <AlertAction>
        <Button
          variant="ghost"
          size="icon-sm"
          onClick={() => setIsDismissed(true)}
          aria-label={t("policies.panel.dismissAlert", { title })}
        >
          <X />
        </Button>
      </AlertAction>
    </Alert>
  );
};

const AboutPoliciesAlert = () => {
  const { t } = useTranslation();
  return (
    <DismissibleAlert title={t("policies.panel.aboutPolicies.title")} icon={<Info />}>
      <p className="mb-3">{t("policies.panel.aboutPolicies.description")}</p>
      <p className="mb-2 font-semibold">{t("policies.panel.aboutPolicies.whyTitle")}</p>
      <ul className="mb-3 ml-2 list-inside list-disc space-y-1">
        <li>{t("policies.panel.aboutPolicies.benefits.toggle")}</li>
        <li>{t("policies.panel.aboutPolicies.benefits.group")}</li>
        <li>{t("policies.panel.aboutPolicies.benefits.inherit")}</li>
      </ul>
      <a
        href="https://docs.litellm.ai/docs/proxy/guardrails/guardrail_policies"
        target="_blank"
        rel="noopener noreferrer"
        className="mt-1 inline-block text-primary underline underline-offset-4"
      >
        {t("policies.panel.aboutPolicies.learnMore")}
      </a>
    </DismissibleAlert>
  );
};

interface PoliciesPanelProps {
  accessToken: string | null;
  userRole?: string;
}

function resolveInitialPoliciesTab(tabParam: string | null | undefined, canViewAgentPolicies: boolean): string {
  return tabParam === "coding-agents" && canViewAgentPolicies ? "coding-agents" : "templates";
}

function CodingAgentsTabTrigger({ enabled, label }: { enabled: boolean; label: string }) {
  return enabled ? <PageTabsTrigger value="coding-agents">{label}</PageTabsTrigger> : null;
}

function CodingAgentsTabContent({ enabled }: { enabled: boolean }) {
  return enabled ? (
    <TabsContent value="coding-agents">
      <AgentPoliciesView embedded />
    </TabsContent>
  ) : null;
}

const PoliciesPanel: React.FC<PoliciesPanelProps> = ({ accessToken, userRole }) => {
  const { t } = useTranslation();
  const searchParams = useSearchParams();
  const canViewAgentPolicies = useCan("viewAgentPolicies");
  const initialTab = resolveInitialPoliciesTab(searchParams?.get("tab"), canViewAgentPolicies);
  const [policiesList, setPoliciesList] = useState<Policy[]>([]);
  const [attachmentsList, setAttachmentsList] = useState<PolicyAttachment[]>([]);
  const [guardrailsList, setGuardrailsList] = useState<Guardrail[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [isAttachmentsLoading, setIsAttachmentsLoading] = useState(false);
  const [isAddPolicyModalVisible, setIsAddPolicyModalVisible] = useState(false);
  const [isAddAttachmentModalVisible, setIsAddAttachmentModalVisible] = useState(false);
  const [editingPolicy, setEditingPolicy] = useState<Policy | null>(null);
  const [selectedPolicyId, setSelectedPolicyId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<string>(initialTab);
  const [isDeleting, setIsDeleting] = useState(false);
  const [policyToDelete, setPolicyToDelete] = useState<Policy | null>(null);
  const [isDeleteModalOpen, setIsDeleteModalOpen] = useState(false);
  const [attachmentToDelete, setAttachmentToDelete] = useState<PolicyAttachment | null>(null);
  const [isDeleteAttachmentModalOpen, setIsDeleteAttachmentModalOpen] = useState(false);
  const [isGuardrailSelectionModalOpen, setIsGuardrailSelectionModalOpen] = useState(false);
  const [selectedTemplate, setSelectedTemplate] = useState<any>(null);
  const [existingGuardrailNames, setExistingGuardrailNames] = useState<Set<string>>(new Set());
  const [isCreatingGuardrails, setIsCreatingGuardrails] = useState(false);
  const [showFlowBuilder, setShowFlowBuilder] = useState(false);
  const [isParameterModalOpen, setIsParameterModalOpen] = useState(false);
  const [isEnrichingTemplate, setIsEnrichingTemplate] = useState(false);
  const [pendingTemplate, setPendingTemplate] = useState<any>(null);
  const [isAiSuggestionModalOpen, setIsAiSuggestionModalOpen] = useState(false);
  const [loadedTemplates, setLoadedTemplates] = useState<any[]>([]);
  const [templateQueue, setTemplateQueue] = useState<any[]>([]);
  const [templateQueueProgress, setTemplateQueueProgress] = useState<{ current: number; total: number } | null>(null);

  const isAdmin = userRole ? isAdminRole(userRole) : false;

  const fetchPolicies = useCallback(async () => {
    if (!accessToken) return;

    setIsLoading(true);
    try {
      const response = await getPoliciesList(accessToken);
      setPoliciesList(response.policies || []);
    } catch (error) {
      console.error("Error fetching policies:", error);
      toast.error(t("policies.panel.toasts.fetchPoliciesFailed"));
    } finally {
      setIsLoading(false);
    }
  }, [accessToken, t]);

  const fetchAttachments = useCallback(async () => {
    if (!accessToken) return;

    setIsAttachmentsLoading(true);
    try {
      const response = await getPolicyAttachmentsList(accessToken);
      setAttachmentsList(response.attachments || []);
    } catch (error) {
      console.error("Error fetching attachments:", error);
      toast.error(t("policies.panel.toasts.fetchAttachmentsFailed"));
    } finally {
      setIsAttachmentsLoading(false);
    }
  }, [accessToken, t]);

  const fetchGuardrails = useCallback(async () => {
    if (!accessToken) return;

    try {
      const response = await getGuardrailsList(accessToken);
      setGuardrailsList(response.guardrails || []);
    } catch (error) {
      console.error("Error fetching guardrails:", error);
    }
  }, [accessToken]);

  useEffect(() => {
    fetchPolicies();
    fetchAttachments();
    fetchGuardrails();
  }, [fetchPolicies, fetchAttachments, fetchGuardrails]);

  const handleAddPolicy = () => {
    if (selectedPolicyId) {
      setSelectedPolicyId(null);
    }
    setEditingPolicy(null);
    setIsAddPolicyModalVisible(true);
  };

  const handleCloseModal = () => {
    setIsAddPolicyModalVisible(false);
    setEditingPolicy(null);
  };

  const handleSuccess = () => {
    fetchPolicies();
    setEditingPolicy(null);
  };

  const handleDeleteClick = (policyId: string, policyName: string) => {
    const policy = policiesList.find((p) => p.policy_id === policyId) || null;
    setPolicyToDelete(policy);
    setIsDeleteModalOpen(true);
  };

  const handleDeleteConfirm = async () => {
    if (!policyToDelete || !accessToken) return;

    setIsDeleting(true);
    try {
      await deletePolicyCall(accessToken, policyToDelete.policy_id);
      toast.success(t("policies.deletePolicy.toasts.success", { name: policyToDelete.policy_name }));
      await fetchPolicies();
    } catch (error) {
      console.error("Error deleting policy:", error);
      toast.error(t("policies.deletePolicy.toasts.error"));
    } finally {
      setIsDeleting(false);
      setIsDeleteModalOpen(false);
      setPolicyToDelete(null);
    }
  };

  const handleDeleteCancel = () => {
    setIsDeleteModalOpen(false);
    setPolicyToDelete(null);
  };

  const deleteAttachmentMutation = useDeletePolicyAttachment({
    accessToken,
    onSuccess: fetchAttachments,
  });

  const handleDeleteAttachmentClick = (attachmentId: string) => {
    const attachment = attachmentsList.find((a) => a.attachment_id === attachmentId) || null;
    setAttachmentToDelete(attachment);
    setIsDeleteAttachmentModalOpen(true);
  };

  const handleAttachmentDeleteCancel = () => {
    setIsDeleteAttachmentModalOpen(false);
    setAttachmentToDelete(null);
  };

  const handleAttachmentDeleteConfirm = () => {
    if (!attachmentToDelete) return;
    deleteAttachmentMutation.mutate(attachmentToDelete.attachment_id, {
      onSettled: () => {
        setIsDeleteAttachmentModalOpen(false);
        setAttachmentToDelete(null);
      },
    });
  };

  const handleAttachmentSuccess = () => {
    fetchAttachments();
  };

  const handleUseTemplate = async (template: any) => {
    if (!accessToken) {
      toast.error(t("policies.panel.toasts.authRequired"));
      return;
    }

    // If template has parameters, show parameter modal first
    if (template.parameters && template.parameters.length > 0) {
      setPendingTemplate(template);
      setIsParameterModalOpen(true);
      return;
    }

    await proceedWithTemplate(template);
  };

  const proceedWithTemplate = async (template: any) => {
    if (!accessToken) return;

    try {
      const existingGuardrailsResponse = await getGuardrailsList(accessToken);
      const existingNames = new Set<string>(
        existingGuardrailsResponse.guardrails?.map((g: any) => g.guardrail_name as string) || [],
      );

      setExistingGuardrailNames(existingNames);
      setSelectedTemplate(template);
      setIsGuardrailSelectionModalOpen(true);
    } catch (error) {
      console.error("Error fetching guardrails:", error);
      toast.error(t("policies.panel.toasts.loadGuardrailsFailed"));
    }
  };

  const substituteParameters = (template: any, parameters: Record<string, string>): any => {
    let templateStr = JSON.stringify(template);
    for (const [key, value] of Object.entries(parameters)) {
      templateStr = templateStr.replace(new RegExp(`\\{\\{${key}\\}\\}`, "g"), value);
    }
    return JSON.parse(templateStr);
  };

  const handleParameterConfirm = async (
    parameters: Record<string, string>,
    enrichmentOptions?: { model?: string; competitors?: string[] },
  ) => {
    if (!accessToken || !pendingTemplate) return;

    setIsEnrichingTemplate(true);

    try {
      let enrichedTemplate = pendingTemplate;

      if (pendingTemplate.llm_enrichment) {
        // Call backend to enrich template with LLM-discovered data (or user-provided competitors)
        const enrichResult = await enrichPolicyTemplate(
          accessToken,
          pendingTemplate.id,
          parameters,
          enrichmentOptions?.model,
          enrichmentOptions?.competitors,
        );
        // The backend returns the enriched guardrailDefinitions + discovered competitors
        enrichedTemplate = {
          ...pendingTemplate,
          guardrailDefinitions: enrichResult.guardrailDefinitions,
          discoveredCompetitors: enrichResult.competitors || [],
        };
      }

      // Substitute parameters in template
      enrichedTemplate = substituteParameters(enrichedTemplate, parameters);

      setIsParameterModalOpen(false);
      setIsEnrichingTemplate(false);
      setPendingTemplate(null);

      await proceedWithTemplate(enrichedTemplate);
    } catch (error) {
      console.error("Error enriching template:", error);
      toast.error(t("policies.panel.toasts.configureTemplateFailed"));
      setIsEnrichingTemplate(false);
    }
  };

  const handleParameterCancel = () => {
    setIsParameterModalOpen(false);
    setPendingTemplate(null);
  };

  const handleGuardrailSelectionConfirm = async (selectedGuardrailDefinitions: any[]) => {
    if (!accessToken || !selectedTemplate) return;

    setIsCreatingGuardrails(true);

    try {
      const createdGuardrails: string[] = [];
      const failedGuardrails: string[] = [];

      // Create selected guardrails
      for (const guardrailDef of selectedGuardrailDefinitions) {
        const guardrailName = guardrailDef.guardrail_name;

        try {
          await createGuardrailCall(accessToken, guardrailDef);
          createdGuardrails.push(guardrailName);
        } catch (error) {
          console.error(`Failed to create guardrail "${guardrailName}":`, error);
          failedGuardrails.push(guardrailName);
        }
      }

      // Refresh guardrails list
      await fetchGuardrails();

      // Close modal
      setIsGuardrailSelectionModalOpen(false);
      setIsCreatingGuardrails(false);

      // Pre-fill the add policy form with template data
      setEditingPolicy(selectedTemplate.templateData as Policy);
      setIsAddPolicyModalVisible(true);
      setActiveTab("policies");

      // Show success message
      if (createdGuardrails.length > 0) {
        toast.success(t("policies.panel.toasts.guardrailsCreated", { count: createdGuardrails.length }));
      } else {
        toast.success(t("policies.panel.toasts.templateReady"));
      }

      if (failedGuardrails.length > 0) {
        toast.warning(
          t("policies.panel.toasts.guardrailsFailed", {
            failed: failedGuardrails.length,
            names: failedGuardrails.join(", "),
          }),
        );
      }

      // Process next template in queue if any
      if (templateQueue.length > 0) {
        const [nextTemplate, ...remaining] = templateQueue;
        setTemplateQueue(remaining);
        setTemplateQueueProgress((prev) => (prev ? { ...prev, current: prev.current + 1 } : null));
        // Small delay so user can see the success message
        setTimeout(() => handleUseTemplate(nextTemplate), 500);
      } else {
        setTemplateQueueProgress(null);
      }
    } catch (error) {
      setIsCreatingGuardrails(false);
      setTemplateQueue([]);
      setTemplateQueueProgress(null);
      console.error("Error creating guardrails:", error);
      toast.error(t("policies.panel.toasts.createGuardrailsFailed"));
    }
  };

  const handleGuardrailSelectionCancel = () => {
    setIsGuardrailSelectionModalOpen(false);
    setSelectedTemplate(null);
    setTemplateQueue([]);
    setTemplateQueueProgress(null);
  };

  if (showFlowBuilder) {
    return (
      <FlowBuilderPage
        onBack={() => {
          setShowFlowBuilder(false);
          setEditingPolicy(null);
        }}
        onSuccess={() => {
          fetchPolicies();
          setEditingPolicy(null);
        }}
        accessToken={accessToken}
        editingPolicy={editingPolicy}
        availableGuardrails={guardrailsList}
        createPolicy={createPolicyCall}
        updatePolicy={updatePolicyCall}
        onVersionCreated={(newPolicy) => {
          setEditingPolicy(newPolicy);
          fetchPolicies();
        }}
        onSelectVersion={(policy) => {
          setEditingPolicy(policy);
        }}
        onVersionStatusUpdated={(updatedPolicy) => {
          setEditingPolicy(updatedPolicy);
          fetchPolicies();
        }}
      />
    );
  }

  return (
    <>
      <PageContent>
        <PageTabs value={activeTab} onValueChange={setActiveTab}>
          <PageHeader>
            <PageHeaderTitle>
              <ScrollText />
              {t("shell.nav.items.policies")}
            </PageHeaderTitle>
            <PageHeaderDescription>{t("shell.pageDescriptions.policies")}</PageHeaderDescription>
            <PageHeaderControls>
              <PageTabsBar
                actions={
                  activeTab === "policies" && (
                    <Button onClick={handleAddPolicy} disabled={!accessToken}>
                      {t("policies.panel.addPolicy")}
                    </Button>
                  )
                }
              >
                <PageTabsTrigger value="templates">{t("policies.panel.tabs.templates")}</PageTabsTrigger>
                <PageTabsTrigger value="policies">{t("policies.panel.tabs.policies")}</PageTabsTrigger>
                <PageTabsTrigger value="attachments">{t("policies.panel.tabs.attachments")}</PageTabsTrigger>
                <PageTabsTrigger value="simulator">{t("policies.panel.tabs.simulator")}</PageTabsTrigger>
                <CodingAgentsTabTrigger enabled={canViewAgentPolicies} label={t("policies.panel.tabs.codingAgents")} />
              </PageTabsBar>
            </PageHeaderControls>
          </PageHeader>

          <TabsContent value="templates" keepMounted>
            <AboutPoliciesAlert />
            <PolicyTemplates
              onUseTemplate={handleUseTemplate}
              onOpenAiSuggestion={() => setIsAiSuggestionModalOpen(true)}
              onTemplatesLoaded={setLoadedTemplates}
              accessToken={accessToken}
            />
          </TabsContent>

          <TabsContent value="policies" keepMounted>
            <AboutPoliciesAlert />

            {selectedPolicyId ? (
              <PolicyInfoView
                policyId={selectedPolicyId}
                onClose={() => setSelectedPolicyId(null)}
                onEdit={(policy) => {
                  setEditingPolicy(policy);
                  setSelectedPolicyId(null);
                  setShowFlowBuilder(true);
                }}
                accessToken={accessToken}
                isAdmin={isAdmin}
                getPolicy={getPolicyInfo}
              />
            ) : (
              <PolicyTable
                policies={policiesList}
                isLoading={isLoading}
                onDeleteClick={handleDeleteClick}
                onEditClick={(policy) => {
                  setEditingPolicy(policy);
                  setShowFlowBuilder(true);
                }}
                onViewClick={(policyId) => setSelectedPolicyId(policyId)}
                isAdmin={isAdmin}
              />
            )}

            <AddPolicyForm
              visible={isAddPolicyModalVisible}
              onClose={handleCloseModal}
              onSuccess={handleSuccess}
              onOpenFlowBuilder={() => {
                setIsAddPolicyModalVisible(false);
                setShowFlowBuilder(true);
              }}
              accessToken={accessToken}
              editingPolicy={editingPolicy}
              existingPolicies={policiesList}
              availableGuardrails={guardrailsList}
              createPolicy={createPolicyCall}
              updatePolicy={updatePolicyCall}
            />

            <DeleteResourceModal
              isOpen={isDeleteModalOpen}
              title={t("policies.deletePolicy.title")}
              message={t("policies.deletePolicy.message", { name: String(policyToDelete?.policy_name) })}
              resourceInformationTitle={t("policies.deletePolicy.infoTitle")}
              resourceInformation={[
                { label: t("policies.deletePolicy.fields.name"), value: policyToDelete?.policy_name },
                { label: t("policies.deletePolicy.fields.id"), value: policyToDelete?.policy_id, code: true },
                { label: t("policies.deletePolicy.fields.description"), value: policyToDelete?.description || "-" },
                { label: t("policies.deletePolicy.fields.inherit"), value: policyToDelete?.inherit || "-" },
              ]}
              onCancel={handleDeleteCancel}
              onOk={handleDeleteConfirm}
              confirmLoading={isDeleting}
            />
          </TabsContent>

          <TabsContent value="attachments" keepMounted>
            <DismissibleAlert title={t("policies.panel.aboutAttachments.title")} icon={<Info />}>
              <p className="mb-3">{t("policies.panel.aboutAttachments.description")}</p>
              <p className="mb-2 font-semibold">{t("policies.panel.aboutAttachments.scopesTitle")}</p>
              <ul className="mb-3 ml-2 list-inside list-disc space-y-1">
                <li>
                  <Trans i18nKey="policies.panel.aboutAttachments.scopes.global" components={{ strong: <strong /> }} />
                </li>
                <li>
                  <Trans i18nKey="policies.panel.aboutAttachments.scopes.teams" components={{ strong: <strong /> }} />
                </li>
                <li>
                  <Trans i18nKey="policies.panel.aboutAttachments.scopes.keys" components={{ strong: <strong /> }} />
                </li>
                <li>
                  <Trans i18nKey="policies.panel.aboutAttachments.scopes.models" components={{ strong: <strong /> }} />
                </li>
                <li>
                  <Trans
                    i18nKey="policies.panel.aboutAttachments.scopes.tags"
                    components={{ strong: <strong />, code: <code /> }}
                  />
                </li>
              </ul>
              <a
                href="https://docs.litellm.ai/docs/proxy/guardrails/guardrail_policies#attachments"
                target="_blank"
                rel="noopener noreferrer"
                className="mt-1 inline-block text-primary underline underline-offset-4"
              >
                {t("policies.panel.aboutAttachments.learnMore")}
              </a>
            </DismissibleAlert>

            <DismissibleAlert title={t("policies.panel.enterpriseNotice.title")} icon={<TriangleAlert />}>
              {t("policies.panel.enterpriseNotice.description")}
            </DismissibleAlert>

            <div className="mb-4 flex items-center justify-between">
              <Button
                onClick={() => setIsAddAttachmentModalVisible(true)}
                disabled={!accessToken || policiesList.length === 0}
              >
                {t("policies.panel.addAttachment")}
              </Button>
            </div>

            <AttachmentTable
              attachments={attachmentsList}
              isLoading={isAttachmentsLoading}
              onDeleteClick={handleDeleteAttachmentClick}
              isAdmin={isAdmin}
              accessToken={accessToken}
            />

            <AddAttachmentForm
              visible={isAddAttachmentModalVisible}
              onClose={() => setIsAddAttachmentModalVisible(false)}
              onSuccess={handleAttachmentSuccess}
              accessToken={accessToken}
              policies={policiesList}
              createAttachment={createPolicyAttachmentCall}
            />
          </TabsContent>

          <TabsContent value="simulator" keepMounted>
            <PolicyTestPanel accessToken={accessToken} />
          </TabsContent>

          <CodingAgentsTabContent enabled={canViewAgentPolicies} />
        </PageTabs>
      </PageContent>

      <DeleteResourceModal
        isOpen={isDeleteAttachmentModalOpen}
        title={t("policies.deleteAttachment.title")}
        message={t("policies.deleteAttachment.message")}
        resourceInformationTitle={t("policies.deleteAttachment.infoTitle")}
        resourceInformation={[
          {
            label: t("policies.deleteAttachment.fields.attachmentId"),
            value: attachmentToDelete?.attachment_id,
            code: true,
          },
          { label: t("policies.deleteAttachment.fields.policy"), value: attachmentToDelete?.policy_name ?? "-" },
          { label: t("policies.deleteAttachment.fields.scope"), value: attachmentToDelete?.scope ?? "-" },
        ]}
        onCancel={handleAttachmentDeleteCancel}
        onOk={handleAttachmentDeleteConfirm}
        confirmLoading={deleteAttachmentMutation.isPending}
      />

      <GuardrailSelectionModal
        visible={isGuardrailSelectionModalOpen}
        template={selectedTemplate}
        existingGuardrails={existingGuardrailNames}
        onConfirm={handleGuardrailSelectionConfirm}
        onCancel={handleGuardrailSelectionCancel}
        isLoading={isCreatingGuardrails}
        progressInfo={templateQueueProgress}
      />

      <TemplateParameterModal
        visible={isParameterModalOpen}
        template={pendingTemplate}
        onConfirm={handleParameterConfirm}
        onCancel={handleParameterCancel}
        isLoading={isEnrichingTemplate}
        accessToken={accessToken || ""}
      />

      <AiSuggestionModal
        visible={isAiSuggestionModalOpen}
        onSelectTemplates={(selectedTemplates) => {
          setIsAiSuggestionModalOpen(false);
          if (selectedTemplates.length > 0) {
            // Queue all templates: process first immediately, queue the rest
            const [first, ...rest] = selectedTemplates;
            setTemplateQueue(rest);
            setTemplateQueueProgress(
              selectedTemplates.length > 1 ? { current: 1, total: selectedTemplates.length } : null,
            );
            handleUseTemplate(first);
          }
        }}
        onCancel={() => setIsAiSuggestionModalOpen(false)}
        accessToken={accessToken}
        allTemplates={loadedTemplates}
      />
    </>
  );
};

export default PoliciesPanel;
