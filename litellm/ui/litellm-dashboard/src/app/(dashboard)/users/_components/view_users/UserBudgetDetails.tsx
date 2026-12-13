import React from "react";
import { useTranslation } from "react-i18next";
import { UserInfoV2Response } from "@/components/networking";
import { formatNumberWithCommas } from "@/utils/dataUtils";
import { getBudgetDurationLabel } from "@/components/common_components/budget_duration_dropdown";
import { budgetLimitsToEntries } from "@/components/key_team_helpers/budgetLimitsPayload";
import { ModelMaxBudget, modelMaxBudgetToEntries } from "@/components/key_team_helpers/ModelMaxBudgetEditor";

interface UserBudgetDetailsProps {
  userData: Pick<
    UserInfoV2Response,
    | "max_budget"
    | "budget_duration"
    | "budget_limits"
    | "budget_limits_usage"
    | "model_max_budget"
    | "model_max_budget_usage"
  >;
}

export const UserBudgetDetails: React.FC<UserBudgetDetailsProps> = ({ userData }) => {
  const { t } = useTranslation();
  const unlimited = t("users.userInfo.unlimited");
  const budgetWindowEntries = budgetLimitsToEntries(userData.budget_limits);
  const modelBudgetEntries = modelMaxBudgetToEntries(userData.model_max_budget as ModelMaxBudget | null | undefined);

  return (
    <>
      <div>
        <p className="font-medium">{t("users.userInfo.details.maxBudget")}</p>
        <p>
          {userData.max_budget !== null && userData.max_budget !== undefined
            ? `$${formatNumberWithCommas(userData.max_budget, 4)}`
            : unlimited}
        </p>
      </div>

      <div>
        <p className="font-medium">{t("users.userInfo.details.budgetReset")}</p>
        <p>{getBudgetDurationLabel(userData.budget_duration ?? null)}</p>
      </div>

      {budgetWindowEntries.length > 0 && (
        <div>
          <p className="font-medium">{t("users.userInfo.details.budgetWindows")}</p>
          <div className="space-y-1 mt-1">
            {budgetWindowEntries.map(({ budget_duration, max_budget }, index) => {
              const spent = userData.budget_limits_usage?.[budget_duration]?.current_spend;
              const windowLine = {
                duration: budget_duration,
                limit: max_budget ?? "?",
              };
              return (
                <p key={`${budget_duration}-${index}`}>
                  {spent === undefined
                    ? t("users.userInfo.details.budgetWindow.line", windowLine)
                    : t("users.userInfo.details.budgetWindow.lineWithSpent", {
                        ...windowLine,
                        spent,
                      })}
                </p>
              );
            })}
          </div>
        </div>
      )}

      {modelBudgetEntries.length > 0 && (
        <div>
          <p className="font-medium">{t("users.userInfo.details.perModelBudgets")}</p>
          <div className="space-y-1 mt-1">
            {modelBudgetEntries.map(({ model, budgetLimit, timePeriod }) => {
              const spent = model === null ? undefined : userData.model_max_budget_usage?.[model]?.current_spend;
              const budgetLine = { model, limit: budgetLimit ?? "?", period: timePeriod };
              return (
                <p key={model}>
                  {spent === undefined
                    ? t("users.userInfo.details.perModelBudget.line", budgetLine)
                    : t("users.userInfo.details.perModelBudget.lineWithSpent", { ...budgetLine, spent })}
                </p>
              );
            })}
          </div>
        </div>
      )}
    </>
  );
};
