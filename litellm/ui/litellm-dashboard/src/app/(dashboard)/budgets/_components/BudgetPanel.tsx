/**
 * The parent pane, showing list of budgets
 *
 */

import { PageTabs, PageTabsBar, PageTabsTrigger } from "@/components/shared/Page";
import { Plus, UserPlus, Wallet } from "lucide-react";
import React, { useCallback, useState } from "react";
import { useTranslation } from "react-i18next";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { prism } from "react-syntax-highlighter/dist/esm/styles/prism";

import { useSyntaxTheme } from "@/hooks/useSyntaxTheme";
import { PageHeader, PageHeaderControls, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import { toast } from "@/lib/toast";
import { useBudgetList, useDeleteBudget, budgetItem } from "@/app/(dashboard)/hooks/budgets/useBudgets";
import AssignBudgetModal from "./AssignBudgetModal";
import BudgetModal from "./BudgetModal";
import BudgetTable from "./BudgetTable";
import EditBudgetModal from "./EditBudgetModal";
import {
  BUDGET_CREATE_EXAMPLES,
  BUDGET_EXAMPLE_TARGETS,
  BUDGET_UPDATE_EXAMPLES,
  hasBudgetUpdateExample,
} from "./constants";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { isProxyAdminRole } from "@/utils/roles";

interface BudgetSettingsPageProps {
  accessToken: string | null;
}

const BudgetPanel: React.FC<BudgetSettingsPageProps> = ({ accessToken }) => {
  const { t } = useTranslation();
  const syntaxTheme = useSyntaxTheme(prism);
  const [isCreateModelVisible, setIsCreateModelVisible] = useState(false);
  const [isAssignModalVisible, setIsAssignModalVisible] = useState(false);
  const [assignTargetBudget, setAssignTargetBudget] = useState<budgetItem | null>(null);
  const [isEditModalVisible, setIsEditModalVisible] = useState(false);
  const [selectedBudget, setSelectedBudget] = useState<budgetItem | null>(null);
  const [isDeleteModalVisible, setIsDeleteModalVisible] = useState(false);

  const { userRole } = useAuthorized();
  // Admin Viewer follows the read-parity rule: see budgets, no writes.
  const canModify = isProxyAdminRole(userRole ?? "");

  const budgetList = useBudgetList();
  const deleteBudget = useDeleteBudget();

  const handleAssignClick = useCallback(
    (budget: budgetItem | null) => {
      if (accessToken == null) {
        return;
      }
      setAssignTargetBudget(budget);
      setIsAssignModalVisible(true);
    },
    [accessToken],
  );

  // Stable identities keep the memoized column defs stable; new ones remount every header and cell.
  const handleEditCall = useCallback(
    (budget: budgetItem) => {
      if (accessToken == null) {
        return;
      }
      setSelectedBudget(budget);
      setIsEditModalVisible(true);
    },
    [accessToken],
  );

  const handleDeleteClick = useCallback((budget: budgetItem) => {
    setSelectedBudget(budget);
    setIsDeleteModalVisible(true);
  }, []);

  const handleDeleteConfirm = async () => {
    if (!selectedBudget || accessToken == null) {
      return;
    }
    try {
      await deleteBudget.mutateAsync(selectedBudget.budget_id);
      toast.success(t("budgets.panel.toast.deleted"));
    } catch (error) {
      console.error("Error deleting budget:", error);
      toast.fromError(t("budgets.panel.toast.deleteFailed"));
    } finally {
      setIsDeleteModalVisible(false);
      setSelectedBudget(null);
    }
  };

  const handleDeleteCancel = () => {
    setIsDeleteModalVisible(false);
  };

  return (
    <PageTabs defaultValue="budgets">
      <PageHeader>
        <PageHeaderTitle>
          <Wallet />
          {t("budgets.panel.title")}
        </PageHeaderTitle>
        <PageHeaderDescription>{t("budgets.panel.description")}</PageHeaderDescription>
        <PageHeaderControls>
          <PageTabsBar
            actions={
              canModify && (
                <div className="flex items-center gap-2">
                  <Button variant="outline" onClick={() => handleAssignClick(null)}>
                    <UserPlus className="size-4" />
                    {t("budgets.panel.assignButton")}
                  </Button>
                  <Button onClick={() => setIsCreateModelVisible(true)}>
                    <Plus className="size-4" />
                    {t("budgets.panel.createButton")}
                  </Button>
                </div>
              )
            }
          >
            <PageTabsTrigger value="budgets">{t("budgets.panel.tabs.budgets")}</PageTabsTrigger>
            <PageTabsTrigger value="examples">{t("budgets.panel.tabs.examples")}</PageTabsTrigger>
          </PageTabsBar>
        </PageHeaderControls>
      </PageHeader>
      <TabsContent value="budgets" className="flex min-h-0 flex-1 flex-col" keepMounted>
        <div className="flex min-h-0 flex-1 flex-col">
          <BudgetModal isModalVisible={isCreateModelVisible} setIsModalVisible={setIsCreateModelVisible} />
          <AssignBudgetModal
            isModalVisible={isAssignModalVisible}
            setIsModalVisible={setIsAssignModalVisible}
            accessToken={accessToken}
            initialBudget={assignTargetBudget}
          />
          {selectedBudget && (
            <EditBudgetModal
              isModalVisible={isEditModalVisible}
              setIsModalVisible={setIsEditModalVisible}
              existingBudget={selectedBudget}
            />
          )}
          <BudgetTable
            list={budgetList}
            canModify={canModify}
            onAssignClick={handleAssignClick}
            onEditClick={handleEditCall}
            onDeleteClick={handleDeleteClick}
          />
          <DeleteResourceModal
            isOpen={isDeleteModalVisible}
            title={t("budgets.panel.deleteModal.title")}
            message={t("budgets.panel.deleteModal.message")}
            resourceInformationTitle={t("budgets.panel.deleteModal.informationTitle")}
            resourceInformation={[
              { label: t("budgets.panel.deleteModal.budgetId"), value: selectedBudget?.budget_id, code: true },
              { label: t("budgets.panel.deleteModal.maxBudget"), value: selectedBudget?.max_budget },
              { label: t("budgets.panel.deleteModal.tpm"), value: selectedBudget?.tpm_limit },
              { label: t("budgets.panel.deleteModal.rpm"), value: selectedBudget?.rpm_limit },
              { label: t("budgets.panel.deleteModal.tpd"), value: selectedBudget?.tpd_limit },
            ]}
            onCancel={handleDeleteCancel}
            onOk={handleDeleteConfirm}
            confirmLoading={deleteBudget.isPending}
          />
        </div>
      </TabsContent>
      <TabsContent value="examples" className="min-h-0 flex-1 overflow-y-auto" keepMounted>
        <div className="pt-6">
          <p className="text-base text-muted-foreground">{t("budgets.panel.examples.intro")}</p>
          <Tabs defaultValue="key">
            <TabsList variant="line" className="h-auto w-full justify-start rounded-none border-b p-0">
              {BUDGET_EXAMPLE_TARGETS.map((target) => (
                <TabsTrigger key={target} value={target} className="flex-none rounded-none px-4 py-2">
                  {t(`budgets.panel.examples.tabs.${target}`)}
                </TabsTrigger>
              ))}
            </TabsList>
            {BUDGET_EXAMPLE_TARGETS.map((target) => (
              <TabsContent key={target} value={target} keepMounted>
                {hasBudgetUpdateExample(target) && (
                  <>
                    <h3 className="pt-4 text-sm font-medium">{t(`budgets.panel.examples.existing.${target}`)}</h3>
                    <SyntaxHighlighter language="bash" style={syntaxTheme}>
                      {BUDGET_UPDATE_EXAMPLES[target]}
                    </SyntaxHighlighter>
                  </>
                )}
                <h3 className="pt-4 text-sm font-medium">{t(`budgets.panel.examples.create.${target}`)}</h3>
                <SyntaxHighlighter language="bash" style={syntaxTheme}>
                  {BUDGET_CREATE_EXAMPLES[target]}
                </SyntaxHighlighter>
              </TabsContent>
            ))}
          </Tabs>
        </div>
      </TabsContent>
    </PageTabs>
  );
};

export default BudgetPanel;
