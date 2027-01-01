import { parseAsString, useQueryState } from "nuqs";
import { useResetDetailState } from "@/hooks/useUrlTab";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { useManagesRoles } from "@/app/(dashboard)/hooks/roles/useManagesRoles";
import { ControlPlaneActionTooltip } from "@/components/ControlPlaneShared";
import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { User } from "lucide-react";

import BulkEditUserModal from "./BulkEditUsers";
import UserBudgetDialog from "./UserBudgetDialog";
import BulkCreateUsersButton from "@/components/bulk_create_users_button";
import { CreateUserButton } from "@/components/CreateUserButton";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import BetaBadge from "@/components/BetaBadge";
import { PageContent, PageTabs, PageTabsBar, PageTabsTrigger } from "@/components/shared/Page";
import { PageHeader, PageHeaderControls, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { TabsContent } from "@/components/ui/tabs";
import {
  getPossibleUserRoles,
  getProxyBaseUrl,
  invitationCreateCall,
  userListCall,
  UserListResponse,
} from "@/components/networking";
import OnboardingModal, { InvitationLink } from "@/components/onboarding_link";

import { DEBOUNCE_WAIT_MS } from "@/utils/debounceConstants";
import { availableRoleDisplayLabel, all_admin_roles, isAdminRole, isProxyAdminRole } from "@/utils/roles";
import { useDebouncedValue } from "@tanstack/react-pacer/debouncer";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ColumnFiltersState,
  OnChangeFn,
  PaginationState,
  RowSelectionState,
  SortingState,
} from "@tanstack/react-table";
import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import { toast } from "@/lib/toast";
import { modelAvailableCall, userDeleteCall } from "@/components/networking";
import { DefaultUserSettingsForm } from "./default-user-settings/DefaultUserSettingsForm";
import { RolesTab } from "./roles/RolesTab";
import { UsersTable } from "./view_users/UsersTable";
import UserInfoView from "./view_users/user_info_view";
import { UserInfo } from "@/components/networking";

interface ViewUserDashboardProps {
  accessToken: string | null;
  token: string | null;
  userRole: string | null;
  isViewOnly?: boolean;
  userID: string | null;
  teams: any[] | null;
  orgAdminOrgIds?: Array<{ organization_id: string; organization_alias: string }> | null;
  premiumUser?: boolean;
}

const DEFAULT_PAGE_SIZE = 25;

const DEFAULT_SORT_BY = "created_at";

const DEFAULT_SORTING: SortingState = [{ id: DEFAULT_SORT_BY, desc: true }];

const ViewUserDashboard: React.FC<ViewUserDashboardProps> = ({
  accessToken,
  token,
  userRole,
  isViewOnly,
  userID,
  teams,
  orgAdminOrgIds,
  premiumUser = false,
}) => {
  const { t } = useTranslation();
  const controlPlane = useControlPlane();
  const isProxyAdmin = userRole ? isProxyAdminRole(userRole) : false;
  const managesRoles = useManagesRoles();
  const canLoadUsers = Boolean(accessToken && (controlPlane || token) && userRole && userID);
  const queryClient = useQueryClient();

  const [pagination, setPagination] = useState<PaginationState>({ pageIndex: 0, pageSize: DEFAULT_PAGE_SIZE });
  const [sorting, setSorting] = useState<SortingState>(DEFAULT_SORTING);
  const [columnFilters, setColumnFilters] = useState<ColumnFiltersState>([]);
  const [searchInput, setSearchInput] = useState("");
  const [searchQuery] = useDebouncedValue(searchInput, { wait: DEBOUNCE_WAIT_MS });

  const [rowSelection, setRowSelection] = useState<RowSelectionState>({});
  const [selectionMode, setSelectionMode] = useState(false);
  const [isBulkEditModalVisible, setIsBulkEditModalVisible] = useState(false);

  const resetDetailState = useResetDetailState();
  const [selectedUserId, setSelectedUserId] = useQueryState("user", parseAsString.withOptions({ history: "push" }));
  const [openInEditMode, setOpenInEditMode] = useState(false);

  const [isDeleteModalOpen, setIsDeleteModalOpen] = useState(false);
  const [isDeletingUser, setIsDeletingUser] = useState(false);
  const [userToDelete, setUserToDelete] = useState<UserInfo | null>(null);
  const [budgetUser, setBudgetUser] = useState<UserInfo | null>(null);
  const canAdjustBudget = isProxyAdmin && isViewOnly === false;
  const budgetDialogUser = canAdjustBudget ? budgetUser : null;
  const [isInvitationLinkModalVisible, setIsInvitationLinkModalVisible] = useState(false);
  const [invitationLinkData, setInvitationLinkData] = useState<InvitationLink | null>(null);
  const [baseUrl, setBaseUrl] = useState<string | null>(null);
  const [userModels, setUserModels] = useState<string[]>([]);

  useEffect(() => {
    setBaseUrl(getProxyBaseUrl());
  }, []);

  // Fetch available models for bulk edit
  useEffect(() => {
    const fetchUserModels = async () => {
      try {
        if (!userID || !userRole || !accessToken) {
          return;
        }

        const model_available = await modelAvailableCall(accessToken, userID, userRole);
        let available_model_names = model_available["data"].map((element: { id: string }) => element.id);
        setUserModels(available_model_names);
      } catch (error) {
        console.error("Error fetching user models:", error);
      }
    };

    fetchUserModels();
  }, [accessToken, userID, userRole]);

  const getFilterValue = useCallback(
    (columnId: string): string | undefined => {
      const entry = columnFilters.find((filter) => filter.id === columnId);
      return typeof entry?.value === "string" && entry.value.trim() ? entry.value.trim() : undefined;
    },
    [columnFilters],
  );

  const handleSearchChange = useCallback((value: string) => {
    setSearchInput(value);
    setPagination((previous) => ({ ...previous, pageIndex: 0 }));
    setRowSelection({});
  }, []);

  const handleSortingChange = useCallback<OnChangeFn<SortingState>>((updaterOrValue) => {
    setSorting(updaterOrValue);
    setPagination((previous) => ({ ...previous, pageIndex: 0 }));
    setRowSelection({});
  }, []);

  const handleColumnFiltersChange = useCallback<OnChangeFn<ColumnFiltersState>>((updaterOrValue) => {
    setColumnFilters(updaterOrValue);
    setPagination((previous) => ({ ...previous, pageIndex: 0 }));
    setRowSelection({});
  }, []);

  const handlePaginationChange = useCallback<OnChangeFn<PaginationState>>((updaterOrValue) => {
    setPagination(updaterOrValue);
    setRowSelection({});
  }, []);

  const handleUserClick = useCallback(
    (userId: string, openInEdit: boolean = false) => {
      resetDetailState();
      void setSelectedUserId(userId);
      setOpenInEditMode(openInEdit);
    },
    [setSelectedUserId, resetDetailState],
  );

  const handleCloseUserInfo = useCallback(() => {
    resetDetailState();
    void setSelectedUserId(null);
    setOpenInEditMode(false);
  }, [setSelectedUserId, resetDetailState]);

  const handleDelete = useCallback((user: UserInfo) => {
    setUserToDelete(user);
    setIsDeleteModalOpen(true);
  }, []);

  const handleResetPassword = useCallback(
    async (userId: string) => {
      if (!accessToken) {
        toast.fromError(t("users.page.toasts.accessTokenMissing"));
        return;
      }
      try {
        toast.success(t("users.page.toasts.generatingResetLink"));
        const data = await invitationCreateCall(accessToken, userId);
        setInvitationLinkData(data);
        setIsInvitationLinkModalVisible(true);
      } catch (error) {
        toast.fromError(t("users.page.toasts.resetLinkFailed"));
      }
    },
    [accessToken, t],
  );

  const confirmDelete = async () => {
    if (userToDelete && accessToken) {
      try {
        setIsDeletingUser(true);
        await userDeleteCall(accessToken, [userToDelete.user_id]);

        // Update the user list after deletion
        queryClient.setQueriesData<UserListResponse>({ queryKey: ["userList"] }, (previousData) => {
          if (previousData === undefined) return previousData;
          const updatedUsers = previousData.users.filter((user) => user.user_id !== userToDelete.user_id);
          return { ...previousData, users: updatedUsers };
        });

        toast.success(t("users.page.toasts.deleted"));
      } catch (error) {
        console.error("Error deleting user:", error);
        toast.fromError(t("users.page.toasts.deleteFailed"));
      } finally {
        setIsDeleteModalOpen(false);
        setUserToDelete(null);
        setIsDeletingUser(false);
      }
    }
  };

  const cancelDelete = () => {
    setIsDeleteModalOpen(false);
    setUserToDelete(null);
  };

  const handleToggleSelectionMode = () => {
    setSelectionMode(!selectionMode);
    setRowSelection({});
  };

  const handleBulkEditSuccess = () => {
    // Refresh the user list
    queryClient.invalidateQueries({ queryKey: ["userList"] });
    setRowSelection({});
    setSelectionMode(false);
  };

  const activeSort = sorting[0];
  const sortBy = activeSort?.id ?? DEFAULT_SORT_BY;
  const sortOrder: "asc" | "desc" = activeSort?.desc ?? true ? "desc" : "asc";

  const userIdFilter = getFilterValue("user_id");
  const ssoUserIdFilter = getFilterValue("sso_user_id");
  const userRoleFilter = getFilterValue("user_role");
  const teamFilter = getFilterValue("team");
  const searchFilter = searchQuery.trim() || null;

  const userListQueryFilters = {
    page: pagination.pageIndex + 1,
    pageSize: pagination.pageSize,
    search: searchFilter,
    userId: userIdFilter,
    ssoUserId: ssoUserIdFilter,
    role: userRoleFilter,
    team: teamFilter,
    sortBy,
    sortOrder,
    orgAdminOrgIds,
  };

  const userListQuery = useQuery({
    queryKey: ["userList", userListQueryFilters],
    queryFn: async () => {
      if (!accessToken) throw new Error("Access token required");

      return await userListCall(
        accessToken,
        userIdFilter ? [userIdFilter] : null,
        pagination.pageIndex + 1,
        pagination.pageSize,
        null,
        userRoleFilter ?? null,
        teamFilter ?? null,
        ssoUserIdFilter ?? null,
        sortBy,
        sortOrder,
        orgAdminOrgIds ? orgAdminOrgIds.map((o) => o.organization_id) : null,
        searchFilter,
      );
    },
    enabled: canLoadUsers,
    placeholderData: (previousData) => previousData,
  });

  const userRolesQuery = useQuery<Record<string, Record<string, string>>>({
    queryKey: ["userRoles"],
    initialData: () => ({}),
    queryFn: async () => {
      if (!accessToken) throw new Error("Access token required");
      return await getPossibleUserRoles(accessToken);
    },
    enabled: canLoadUsers,
  });
  const possibleUIRoles = userRolesQuery.data;

  const users = useMemo<UserInfo[]>(() => userListQuery.data?.users ?? [], [userListQuery.data]);
  const totalUserCount = userListQuery.data?.total ?? 0;

  const selectedUsers = useMemo(() => users.filter((user) => rowSelection[user.user_id]), [users, rowSelection]);

  if (selectedUserId) {
    return (
      <UserInfoView
        userId={selectedUserId}
        onClose={handleCloseUserInfo}
        accessToken={accessToken}
        userRole={userRole}
        possibleUIRoles={possibleUIRoles}
        initialTab={openInEditMode ? 1 : 0}
        startInEditMode={openInEditMode}
      />
    );
  }

  const usersTable = (
    <UsersTable
      data={users}
      rowCount={totalUserCount}
      isLoading={userListQuery.isLoading || userListQuery.isPlaceholderData}
      possibleUIRoles={possibleUIRoles}
      teams={teams}
      canViewUserUsage={all_admin_roles.includes(userRole ?? "")}
      sorting={sorting}
      onSortingChange={handleSortingChange}
      pagination={pagination}
      onPaginationChange={handlePaginationChange}
      columnFilters={columnFilters}
      onColumnFiltersChange={handleColumnFiltersChange}
      searchValue={searchInput}
      onSearchChange={handleSearchChange}
      selectionEnabled={isProxyAdmin && selectionMode}
      rowSelection={rowSelection}
      onRowSelectionChange={setRowSelection}
      onUserClick={handleUserClick}
      onDeleteUser={handleDelete}
      onResetPassword={handleResetPassword}
      onAdjustBudget={canAdjustBudget ? setBudgetUser : undefined}
    />
  );

  const userActions = (
    <>
      {userListQuery.isLoading && (
        <>
          <Skeleton className="h-9 w-28" />
          <Skeleton className="h-9 w-36" />
          <Skeleton className="h-9 w-28" />
        </>
      )}
      {!userListQuery.isLoading && userID && accessToken && (
        <>
          {isProxyAdmin && (
            <CreateUserButton
              userID={userID}
              accessToken={accessToken}
              possibleUIRoles={possibleUIRoles}
              premiumUser={premiumUser}
            />
          )}

          {isProxyAdmin && (
            <BulkCreateUsersButton accessToken={accessToken} teams={teams} possibleUIRoles={possibleUIRoles} />
          )}

          {isProxyAdmin && (
            <Button
              type="button"
              onClick={handleToggleSelectionMode}
              variant={selectionMode ? "default" : "outline"}
              data-testid="toggle-user-selection"
            >
              {selectionMode ? t("users.page.selection.cancel") : t("users.page.selection.start")}
            </Button>
          )}

          {isProxyAdmin && selectionMode && (
            <Button
              type="button"
              onClick={() => setIsBulkEditModalVisible(true)}
              disabled={selectedUsers.length === 0}
              data-testid="bulk-edit-users"
            >
              {t("users.page.selection.bulkEdit", { count: selectedUsers.length })}
            </Button>
          )}
        </>
      )}
    </>
  );

  return (
    <>
      <PageContent>
        <PageTabs defaultValue="users">
          <PageHeader>
            <PageHeaderTitle>
              <User />
              {t("shell.nav.items.internalUsers")}
            </PageHeaderTitle>
            <PageHeaderDescription>{t("shell.pageDescriptions.users")}</PageHeaderDescription>
            <PageHeaderControls>
              {isProxyAdmin ? (
                <PageTabsBar actions={userActions}>
                  <PageTabsTrigger value="users" className="data-active:text-primary after:bg-primary">
                    {t("users.page.tabs.users")}
                  </PageTabsTrigger>
                  <ControlPlaneActionTooltip reason={controlPlane ? t("controlPlane.actionUnavailable") : undefined}>
                    <PageTabsTrigger
                      value="default-settings"
                      className="data-active:text-primary after:bg-primary"
                      disabled={Boolean(controlPlane)}
                    >
                      {t("users.page.tabs.defaultSettings")}
                    </PageTabsTrigger>
                  </ControlPlaneActionTooltip>
                  {managesRoles && (
                    <PageTabsTrigger value="roles" className="data-active:text-primary after:bg-primary">
                      <BetaBadge>{t("users.page.tabs.roles")}</BetaBadge>
                    </PageTabsTrigger>
                  )}
                </PageTabsBar>
              ) : (
                <div className="flex flex-wrap gap-2">{userActions}</div>
              )}
            </PageHeaderControls>
          </PageHeader>

          {isProxyAdmin ? (
            <>
              <TabsContent value="users" keepMounted>
                {usersTable}
              </TabsContent>

              {!controlPlane && (
                <TabsContent value="default-settings" keepMounted>
                  {!userID || !userRole || !accessToken ? (
                    <div
                      className="flex h-64 items-center justify-center"
                      role="status"
                      aria-label={t("users.page.defaultSettingsLoading")}
                    >
                      <div className="w-full max-w-lg space-y-3">
                        <Skeleton className="h-5 w-1/3" />
                        <Skeleton className="h-5 w-full" />
                        <Skeleton className="h-5 w-full" />
                        <Skeleton className="h-5 w-2/3" />
                      </div>
                    </div>
                  ) : (
                    <DefaultUserSettingsForm possibleUIRoles={possibleUIRoles} />
                  )}
                </TabsContent>
              )}

              {managesRoles && (
                <TabsContent value="roles">
                  <RolesTab />
                </TabsContent>
              )}
            </>
          ) : (
            usersTable
          )}
        </PageTabs>
      </PageContent>

      {budgetDialogUser && accessToken && (
        <UserBudgetDialog user={budgetDialogUser} accessToken={accessToken} onClose={() => setBudgetUser(null)} />
      )}

      {/* Existing Modals */}
      <DeleteResourceModal
        isOpen={isDeleteModalOpen}
        title={t("users.page.deleteModal.title")}
        message={t("users.page.deleteModal.message")}
        resourceInformationTitle={t("users.page.deleteModal.informationTitle")}
        resourceInformation={[
          { label: t("users.page.deleteModal.email"), value: userToDelete?.user_email },
          { label: t("users.page.deleteModal.userId"), value: userToDelete?.user_id, code: true },
          {
            label: t("users.page.deleteModal.globalProxyRole"),
            value:
              (userToDelete?.user_role &&
                availableRoleDisplayLabel(
                  userToDelete.user_role,
                  possibleUIRoles?.[userToDelete.user_role]?.ui_label,
                )) ||
              userToDelete?.user_role ||
              "-",
          },
          { label: t("users.page.deleteModal.totalSpend"), value: userToDelete?.spend?.toFixed(2) },
        ]}
        onCancel={cancelDelete}
        onOk={confirmDelete}
        confirmLoading={isDeletingUser}
      />

      <OnboardingModal
        isInvitationLinkModalVisible={isInvitationLinkModalVisible}
        setIsInvitationLinkModalVisible={setIsInvitationLinkModalVisible}
        baseUrl={baseUrl || ""}
        invitationLinkData={invitationLinkData}
        modalType="resetPassword"
      />

      <BulkEditUserModal
        open={isBulkEditModalVisible}
        onCancel={() => setIsBulkEditModalVisible(false)}
        selectedUsers={selectedUsers}
        possibleUIRoles={possibleUIRoles}
        accessToken={accessToken}
        onSuccess={handleBulkEditSuccess}
        teams={teams}
        userRole={userRole}
        userModels={userModels}
        allowAllUsers={userRole ? isAdminRole(userRole) : false}
      />
    </>
  );
};

export default ViewUserDashboard;
