"use client";

import { Plus, Trash2 } from "lucide-react";
import React, { useId, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { useAssignBudget, type budgetItem } from "@/app/(dashboard)/hooks/budgets/useBudgets";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import CustomerMultiSelect from "@/components/common_components/CustomerMultiSelect";
import { EndUserBudgetSelect } from "@/components/key_team_helpers/EndUserBudgetSelect";
import { SearchSelect, type SearchSelectOption } from "@/components/shared/SearchSelect";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { toast } from "@/lib/toast";
import {
  buildAssignBudgetPayload,
  KNOWN_USER_AGENT_IDS,
  type AssignBudgetFormInput,
  type AssignBudgetValidationError,
  type UserAgentAssignmentDraft,
} from "./assignBudgetPayload";

interface AssignBudgetModalProps {
  readonly isModalVisible: boolean;
  readonly setIsModalVisible: React.Dispatch<React.SetStateAction<boolean>>;
  readonly accessToken: string | null;
  readonly initialBudget?: budgetItem | null;
}

const createEmptyRow = (index: number): UserAgentAssignmentDraft => ({
  id: `ua-row-${index}`,
  userAgent: "",
  teamId: null,
});

interface AssignBudgetFormProps {
  readonly accessToken: string | null;
  readonly initialBudgetId: string | null;
  readonly onClose: () => void;
}

const AssignBudgetForm: React.FC<AssignBudgetFormProps> = ({ accessToken, initialBudgetId, onClose }) => {
  const { t } = useTranslation();
  const formId = useId();
  const budgetSelectId = useId();
  const manualEndUsersId = useId();
  const userAgentDatalistId = useId();

  const [budgetId, setBudgetId] = useState<string | null>(initialBudgetId);
  const [selectedEndUserIds, setSelectedEndUserIds] = useState<string[]>([]);
  const [manualEndUserIds, setManualEndUserIds] = useState("");
  const [nextRowId, setNextRowId] = useState(1);
  const [userAgentRows, setUserAgentRows] = useState<UserAgentAssignmentDraft[]>(() => [createEmptyRow(0)]);
  const [validationError, setValidationError] = useState<AssignBudgetValidationError | null>(null);

  const assignBudget = useAssignBudget();
  const { data: teams } = useTeams({ enabled: true });

  const teamOptions: SearchSelectOption[] = useMemo(
    () =>
      (teams ?? []).map((team) => ({
        value: team.team_id,
        label: team.team_alias || team.team_id,
        sublabel: team.team_alias ? team.team_id : undefined,
      })),
    [teams],
  );

  const handleAddUserAgentRow = () => {
    setUserAgentRows((prev) => [...prev, createEmptyRow(nextRowId)]);
    setNextRowId((prev) => prev + 1);
  };

  const handleRemoveUserAgentRow = (rowId: string) => {
    setUserAgentRows((prev) => (prev.length > 1 ? prev.filter((row) => row.id !== rowId) : [createEmptyRow(0)]));
  };

  const handleUpdateUserAgentRow = (
    rowId: string,
    patch: Partial<Pick<UserAgentAssignmentDraft, "userAgent" | "teamId">>,
  ) => {
    setUserAgentRows((prev) => prev.map((row) => (row.id === rowId ? { ...row, ...patch } : row)));
    if (validationError) {
      setValidationError(null);
    }
  };

  const handleSubmit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const formInput: AssignBudgetFormInput = {
      budgetId,
      selectedEndUserIds,
      manualEndUserIds,
      userAgentRows,
    };
    const result = buildAssignBudgetPayload(formInput);
    if (!result.ok) {
      setValidationError(result.error);
      return;
    }

    setValidationError(null);
    try {
      await assignBudget.mutateAsync(result.payload);
      toast.success(t("budgets.assignModal.toast.assigned"));
      onClose();
    } catch (error) {
      console.error("Error assigning budget:", error);
      toast.fromError(t("budgets.assignModal.toast.failed", { error: String(error) }));
    }
  };

  return (
    <>
      <form id={formId} onSubmit={handleSubmit} className="space-y-5" noValidate>
        <div className="space-y-1.5">
          <Label htmlFor={budgetSelectId}>{t("budgets.assignModal.budgetLabel")}</Label>
          <EndUserBudgetSelect
            id={budgetSelectId}
            accessToken={accessToken}
            value={budgetId}
            onChange={(next) => {
              setBudgetId(next);
              if (validationError) setValidationError(null);
            }}
            canEdit={!assignBudget.isPending}
            excludeWindowBudgets
          />
        </div>

        <div className="space-y-2">
          <div>
            <Label>{t("budgets.assignModal.endUsers.label")}</Label>
            <p className="text-xs text-muted-foreground">{t("budgets.assignModal.endUsers.hint")}</p>
          </div>
          <CustomerMultiSelect
            value={selectedEndUserIds}
            onChange={(next) => {
              setSelectedEndUserIds(next);
              if (validationError) setValidationError(null);
            }}
            disabled={assignBudget.isPending}
          />
          <div className="space-y-1">
            <Label htmlFor={manualEndUsersId} className="text-xs text-muted-foreground">
              {t("budgets.assignModal.endUsers.manualLabel")}
            </Label>
            <Input
              id={manualEndUsersId}
              value={manualEndUserIds}
              onChange={(e) => {
                setManualEndUserIds(e.target.value);
                if (validationError) setValidationError(null);
              }}
              placeholder={t("budgets.assignModal.endUsers.manualPlaceholder")}
              disabled={assignBudget.isPending}
            />
          </div>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between gap-2">
            <div>
              <Label>{t("budgets.assignModal.userAgents.label")}</Label>
              <p className="text-xs text-muted-foreground">{t("budgets.assignModal.userAgents.hint")}</p>
            </div>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={handleAddUserAgentRow}
              disabled={assignBudget.isPending}
            >
              <Plus className="size-3.5" />
              {t("budgets.assignModal.userAgents.addRow")}
            </Button>
          </div>

          <datalist id={userAgentDatalistId}>
            {KNOWN_USER_AGENT_IDS.map((toolId) => (
              <option key={toolId} value={toolId} />
            ))}
          </datalist>

          <div className="space-y-2">
            {userAgentRows.map((row) => (
              <div key={row.id} className="grid grid-cols-1 gap-2 sm:grid-cols-[1fr_1fr_auto]">
                <Input
                  list={userAgentDatalistId}
                  aria-label={t("budgets.assignModal.userAgents.agentAriaLabel")}
                  value={row.userAgent}
                  onChange={(e) => handleUpdateUserAgentRow(row.id, { userAgent: e.target.value })}
                  placeholder={t("budgets.assignModal.userAgents.agentPlaceholder")}
                  disabled={assignBudget.isPending}
                />
                <SearchSelect
                  aria-label={t("budgets.assignModal.userAgents.teamAriaLabel")}
                  placeholder={t("budgets.assignModal.userAgents.teamPlaceholder")}
                  emptyText={t("budgets.assignModal.userAgents.emptyTeams")}
                  options={teamOptions}
                  value={row.teamId}
                  onValueChange={(next) => handleUpdateUserAgentRow(row.id, { teamId: next })}
                  disabled={assignBudget.isPending}
                />
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  aria-label={t("budgets.assignModal.userAgents.removeRow")}
                  onClick={() => handleRemoveUserAgentRow(row.id)}
                  disabled={assignBudget.isPending}
                >
                  <Trash2 className="size-4" />
                </Button>
              </div>
            ))}
          </div>
        </div>

        {validationError && (
          <p role="alert" className="text-sm text-destructive">
            {t(`budgets.assignModal.errors.${validationError}`)}
          </p>
        )}
      </form>

      <DialogFooter>
        <DialogClose render={<Button variant="outline" />}>{t("budgets.assignModal.cancel")}</DialogClose>
        <Button type="submit" form={formId} disabled={assignBudget.isPending}>
          {assignBudget.isPending ? t("budgets.assignModal.submitting") : t("budgets.assignModal.submit")}
        </Button>
      </DialogFooter>
    </>
  );
};

const AssignBudgetModal: React.FC<AssignBudgetModalProps> = ({
  isModalVisible,
  setIsModalVisible,
  accessToken,
  initialBudget = null,
}) => {
  const { t } = useTranslation();
  const handleClose = () => setIsModalVisible(false);

  return (
    <Dialog open={isModalVisible} onOpenChange={(open) => !open && handleClose()}>
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-xl">
        <DialogHeader>
          <DialogTitle className="text-[15px] leading-[22px] font-semibold">
            {t("budgets.assignModal.title")}
          </DialogTitle>
          <DialogDescription>{t("budgets.assignModal.description")}</DialogDescription>
        </DialogHeader>
        {isModalVisible && (
          <AssignBudgetForm
            key={initialBudget?.budget_id ?? "__unselected__"}
            accessToken={accessToken}
            initialBudgetId={initialBudget?.budget_id ?? null}
            onClose={handleClose}
          />
        )}
      </DialogContent>
    </Dialog>
  );
};

export default AssignBudgetModal;
