import type { SkillListQuery } from "@/components/claude_code_plugins/types";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription, PageHeaderControls } from "@/components/shared/PageHeader";
import { Blocks } from "lucide-react";
import { AdminSkillRefreshSchedule } from "@/components/claude_code_plugins/SkillRefreshSchedule";
import { SkillFilters } from "@/components/claude_code_plugins/SkillFilters";
import { useSkillFilters, skillSortQuery } from "@/components/claude_code_plugins/skillCatalog";
import React, { useState } from "react";
import { useQuery, useQueryClient, type QueryKey } from "@tanstack/react-query";
import { Trans, useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import {
  listSkillHubSkills,
  getSkillHubSkill,
  deleteSkillHubSkill,
  setSkillHubVisibility,
  updateSkillHubSkill,
  listSkillSubmissions,
} from "@/components/networking";
import AddPluginForm from "./add_plugin_form";
import PluginTable from "./PluginTable";
import SkillDetail, { skillHubDetail } from "@/components/claude_code_plugins/skill_detail";
import { isProxyAdminRole, isProxyAdminTierRole, isViewOnlySessionRole } from "@/utils/roles";
import { toast } from "@/lib/toast";
import { isPendingSkill, type SkillHubSkill, type SkillMutationResponse } from "@/components/claude_code_plugins/types";
import { useUrlTab } from "@/hooks/useUrlTab";
import SkillSubmissions from "./SkillSubmissions";
import { useUserIdentityLookup } from "@/app/(dashboard)/hooks/users/useUsers";

interface ClaudeCodePluginsPanelProps {
  accessToken: string | null;
  userId?: string | null;
  userRole?: string;
  isViewOnly?: boolean;
}

const scanResultFilter = (scan: string): boolean | undefined => (scan === "all" ? undefined : scan === "yes");

const SKILLS_TABS = ["skills", "submissions"] as const;

function skillPermissions(accessToken: string | null, userRole: string, isViewOnly: boolean) {
  const readOnly =
    isViewOnly || isViewOnlySessionRole(userRole) || ["Admin Viewer", "Internal Viewer"].includes(userRole);
  const canWrite = Boolean(accessToken && userRole) && !readOnly;
  return {
    readOnly,
    canWrite,
    isAdmin: isProxyAdminRole(userRole) && canWrite,
    adminView: isProxyAdminTierRole(userRole),
  };
}

interface CatalogSkillDetailProps {
  userRole: string;
  userId?: string | null;
  isViewOnly: boolean;
  skill: SkillHubSkill;
  accessToken: string | null;
  queryScope: QueryKey;
  canWrite: boolean;
  isAdmin: boolean;
  onBack: () => void;
  onEdit: (skill: SkillHubSkill) => void;
  onRefreshed: (response: SkillMutationResponse) => void;
}

function CatalogSkillDetail({
  userRole,
  userId,
  isViewOnly,
  skill,
  accessToken,
  queryScope,
  canWrite,
  isAdmin,
  onBack,
  onEdit,
  onRefreshed,
}: CatalogSkillDetailProps) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const [changingVisibility, setChangingVisibility] = useState(false);
  const detailKey = [...queryScope, "detail", skill.id, skill.name];
  const detail = useQuery({
    queryKey: detailKey,
    queryFn: () => getSkillHubSkill(accessToken!, skill.name),
    enabled: Boolean(accessToken),
  });
  const displayedSkill = detail.data ?? skill;
  const canChangeVisibility = canWrite && (isAdmin || Boolean(userId && displayedSkill.created_by === userId));
  const checksPublicRequest = !isAdmin && canChangeVisibility && displayedSkill.visibility === "private";
  const pendingPublicQuery = useQuery({
    queryKey: [...queryScope, "pending-public", displayedSkill.name],
    queryFn: () => listSkillSubmissions(accessToken!, { limit: 100, offset: 0, status: "pending_review" }),
    enabled: Boolean(accessToken && checksPublicRequest),
  });
  const pendingPublicRequest = pendingPublicQuery.data?.submissions.find(
    (submission) => submission.skill_name === displayedSkill.name && submission.proposal.visibility === "public",
  );
  const canShowVisibilityAction = canChangeVisibility && detail.isSuccess;
  const publicRequestLoaded = !checksPublicRequest || (pendingPublicQuery.isSuccess && !pendingPublicQuery.isFetching);
  const visibilityActionReady =
    canShowVisibilityAction && !detail.isFetching && !changingVisibility && publicRequestLoaded;
  const publicRequestLabel = checksPublicRequest ? t("skills.panel.requestPublicApproval") : undefined;
  const visibilityActionLabel = pendingPublicRequest ? t("skills.panel.publicApprovalRequested") : publicRequestLabel;
  const changeVisibility = async () => {
    if (!accessToken || !canChangeVisibility || changingVisibility) return;
    setChangingVisibility(true);
    try {
      const needsApproval = !isAdmin && displayedSkill.visibility === "private";
      const updated = needsApproval
        ? await updateSkillHubSkill(accessToken, displayedSkill.name, {
            visibility: "public",
            expected_updated_at: displayedSkill.updated_at,
          })
        : await setSkillHubVisibility(
            accessToken,
            displayedSkill.name,
            displayedSkill.visibility === "public" ? "private" : "public",
          );
      if (isPendingSkill(updated)) {
        onRefreshed(updated);
        await queryClient.invalidateQueries({ queryKey: [...queryScope, "pending-public", displayedSkill.name] });
        toast.success(t("skills.addForm.toasts.submitted"));
        return;
      }
      queryClient.setQueryData(detailKey, updated);
      onRefreshed(updated);
      toast.success(t("skills.panel.visibilityUpdated"));
    } catch (error) {
      toast.error(t("skills.panel.visibilityFailed"));
    } finally {
      setChangingVisibility(false);
    }
  };
  const users = useUserIdentityLookup([displayedSkill.created_by, displayedSkill.approved_by], {
    accessToken,
    userRole,
    isViewOnly,
  });
  return (
    <>
      {detail.isError && (
        <div role="alert" className="text-sm text-destructive">
          {t("skills.panel.detailFailed")}
          <Button variant="link" onClick={() => void detail.refetch()}>
            {t("skills.submissions.retry")}
          </Button>
        </div>
      )}
      <SkillDetail
        skill={skillHubDetail(displayedSkill)}
        users={users}
        onBack={onBack}
        accessToken={accessToken}
        isAdmin={isAdmin}
        onRestored={(restored) => queryClient.setQueryData(detailKey, restored)}
        onEditClick={canWrite && detail.isSuccess && !detail.isFetching ? () => onEdit(detail.data) : undefined}
        onVisibilityClick={visibilityActionReady && !pendingPublicRequest ? () => void changeVisibility() : undefined}
        visibilityActionLabel={visibilityActionLabel}
        canRefresh={canWrite && detail.isSuccess}
        onRefreshed={(response) => {
          if (!isPendingSkill(response)) {
            queryClient.setQueryData(detailKey, response);
          }
          onRefreshed(response);
        }}
      />
    </>
  );
}

const SkillsPanelContent: React.FC<ClaudeCodePluginsPanelProps> = ({
  accessToken,
  userId,
  userRole = "",
  isViewOnly = false,
}) => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const [tab, setTab] = useUrlTab(SKILLS_TABS, "skills");
  const [isAddModalVisible, setIsAddModalVisible] = useState(false);
  const [editingSkill, setEditingSkill] = useState<SkillHubSkill>();
  const [isDeleting, setIsDeleting] = useState(false);
  const [pluginToDelete, setPluginToDelete] = useState<{
    name: string;
    displayName: string;
  } | null>(null);
  const [selectedSkillId, setSelectedSkillId] = useState<string | null>(null);
  const { readOnly, canWrite, isAdmin, adminView } = skillPermissions(accessToken, userRole, isViewOnly);
  const queryScope = ["skill-hub", accessToken, userRole, readOnly] as const;
  const showForm = Boolean(isAddModalVisible || editingSkill) && canWrite;
  const filters = useSkillFilters();
  const { pagination, onPaginationChange, sorting, onSortingChange } = filters;
  const { pageIndex, pageSize } = pagination;
  const catalogQuery: SkillListQuery & { limit: number; offset: number } = {
    limit: pageSize,
    offset: pageIndex * pageSize,
    query: filters.search,
    tag: filters.tag,
    security_scan_passed: scanResultFilter(filters.scan),
    ...skillSortQuery(sorting),
  };
  const plugins = useQuery({
    queryKey: [...queryScope, "published", catalogQuery],
    queryFn: () => listSkillHubSkills(accessToken!, catalogQuery),
    enabled: Boolean(accessToken),
  });
  const pluginsList = plugins.data?.skills ?? [];
  const users = useUserIdentityLookup(
    pluginsList.flatMap((skill) => [skill.created_by, skill.approved_by]),
    { accessToken, userRole, isViewOnly: readOnly },
  );
  const selectedSkill = pluginsList.find((plugin) => plugin.id === selectedSkillId);
  const refreshSkills = async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: queryScope, refetchType: "all" }),
      queryClient.invalidateQueries({ queryKey: ["skill-versions"], refetchType: "all" }),
    ]);
  };
  const handleSaved = async (response: SkillMutationResponse) => {
    if (isPendingSkill(response)) {
      await queryClient.invalidateQueries({ queryKey: [...queryScope, "submissions"], refetchType: "all" });
      return;
    }
    await refreshSkills();
  };

  const handleDeleteClick = (pluginName: string, displayName: string) => {
    setPluginToDelete({ name: pluginName, displayName });
  };

  const handleDeleteConfirm = async () => {
    if (!pluginToDelete || !accessToken || !isAdmin) return;

    setIsDeleting(true);
    try {
      await deleteSkillHubSkill(accessToken, pluginToDelete.name);
      toast.success(t("skills.panel.toasts.deleted", { name: pluginToDelete.displayName }));
      await refreshSkills();
    } catch (error) {
      console.error("Error deleting skill:", error);
      toast.error(t("skills.panel.toasts.deleteFailed"));
    } finally {
      setIsDeleting(false);
      setPluginToDelete(null);
    }
  };

  return (
    <PageContent>
      {selectedSkill ? (
        <CatalogSkillDetail
          userRole={userRole}
          userId={userId}
          isViewOnly={readOnly}
          skill={selectedSkill}
          isAdmin={isAdmin}
          accessToken={accessToken}
          queryScope={queryScope}
          canWrite={canWrite}
          onBack={() => setSelectedSkillId(null)}
          onEdit={setEditingSkill}
          onRefreshed={(response) => void handleSaved(response)}
        />
      ) : (
        <>
          <PageHeader>
            <PageHeaderTitle>
              <Blocks />
              {t("skills.panel.title")}
            </PageHeaderTitle>
            <PageHeaderDescription>{t("skills.panel.intro")}</PageHeaderDescription>
            <PageHeaderControls>
              <Button onClick={() => setIsAddModalVisible(true)} disabled={!canWrite}>
                {t("skills.panel.addButton")}
              </Button>
            </PageHeaderControls>
          </PageHeader>

          <Tabs
            value={tab}
            onValueChange={(value) => setTab(value === "submissions" ? "submissions" : "skills")}
            className="gap-6"
          >
            <TabsList variant="line">
              <TabsTrigger value="skills">{t("skills.panel.tabs.skills")}</TabsTrigger>
              <TabsTrigger value="submissions">
                {t(adminView ? "skills.panel.tabs.submissions" : "skills.panel.tabs.mySubmissions")}
              </TabsTrigger>
            </TabsList>
            <TabsContent value="skills">
              <AdminSkillRefreshSchedule accessToken={accessToken} isAdmin={isAdmin} />
              <div className="my-4">
                <SkillFilters {...filters} tags={plugins.data?.tags ?? []} />
              </div>
              {plugins.isError && (
                <div role="alert" className="my-3 text-sm text-destructive">
                  {t("skills.panel.loadFailed")}
                  <Button variant="link" onClick={() => void plugins.refetch()}>
                    {t("skills.submissions.retry")}
                  </Button>
                </div>
              )}
              <PluginTable
                users={users}
                pluginsList={pluginsList}
                isLoading={plugins.isLoading}
                filtered={filters.active}
                sorting={sorting}
                onSortingChange={onSortingChange}
                onDeleteClick={handleDeleteClick}
                isAdmin={isAdmin}
                onPluginClick={setSelectedSkillId}
              />
              <div className="mt-4 flex items-center justify-end gap-3">
                <span>{t("skills.submissions.page", { page: pageIndex + 1 })}</span>
                <Button
                  variant="outline"
                  disabled={pageIndex === 0 || plugins.isFetching}
                  onClick={() => onPaginationChange({ pageIndex: pageIndex - 1, pageSize })}
                >
                  {t("skills.submissions.previous")}
                </Button>
                <Button
                  variant="outline"
                  disabled={plugins.data?.next_offset == null || plugins.isFetching || plugins.isError}
                  onClick={() => onPaginationChange({ pageIndex: pageIndex + 1, pageSize })}
                >
                  {t("skills.submissions.next")}
                </Button>
              </div>
            </TabsContent>
            <TabsContent value="submissions">
              {accessToken && (
                <SkillSubmissions
                  userRole={userRole}
                  isViewOnly={readOnly}
                  accessToken={accessToken}
                  queryScope={queryScope}
                  canReview={isAdmin}
                  canWrite={canWrite}
                  adminView={adminView}
                  onChanged={refreshSkills}
                />
              )}
            </TabsContent>
          </Tabs>
        </>
      )}

      {showForm && (
        <AddPluginForm
          key={editingSkill ? editingSkill.id : "new"}
          visible
          skill={editingSkill}
          requiresApproval={!isAdmin}
          onClose={() => {
            setIsAddModalVisible(false);
            setEditingSkill(undefined);
          }}
          accessToken={accessToken}
          onSuccess={(response) => void handleSaved(response)}
        />
      )}

      {pluginToDelete && (
        <AlertDialog
          open
          onOpenChange={(open) => {
            if (!open) setPluginToDelete(null);
          }}
        >
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>{t("skills.panel.deleteDialog.title")}</AlertDialogTitle>
              <AlertDialogDescription>
                <Trans
                  i18nKey="skills.panel.deleteDialog.confirm"
                  components={{ name: <strong>{pluginToDelete.displayName}</strong> }}
                />
              </AlertDialogDescription>
              <p className="text-sm text-muted-foreground">{t("skills.panel.deleteDialog.irreversible")}</p>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>{t("skills.panel.deleteDialog.cancel")}</AlertDialogCancel>
              <Button variant="destructive" onClick={handleDeleteConfirm} disabled={isDeleting}>
                {t("skills.panel.deleteDialog.delete")}
              </Button>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      )}
    </PageContent>
  );
};

const ClaudeCodePluginsPanel: React.FC<ClaudeCodePluginsPanelProps> = (props) => (
  <SkillsPanelContent key={`${props.accessToken}:${props.userRole}:${props.isViewOnly}`} {...props} />
);

export default ClaudeCodePluginsPanel;
