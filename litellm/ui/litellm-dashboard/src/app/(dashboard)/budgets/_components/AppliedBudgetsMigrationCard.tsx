import React from "react";
import { useTranslation } from "react-i18next";

import {
  useAppliedBudgetsMigration,
  useSetAppliedBudgetsMode,
} from "@/app/(dashboard)/hooks/budgets/useAppliedBudgetsMigration";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { toast } from "@/lib/toast";

import { nextModes, type AppliedBudgetsMode } from "./appliedBudgetsMigration";

const AppliedBudgetsMigrationCard: React.FC = () => {
  const { t } = useTranslation();
  const migration = useAppliedBudgetsMigration(true);
  const setMode = useSetAppliedBudgetsMode();

  const handleSwitch = async (mode: AppliedBudgetsMode) => {
    try {
      await setMode.mutateAsync(mode);
      toast.success(t(`budgets.appliedMigration.toast.${mode}`));
    } catch (error) {
      toast.fromError(error instanceof Error ? error.message : t("budgets.appliedMigration.toast.failed"));
    }
  };

  if (migration.isError) {
    return <p className="pt-6 text-sm text-destructive">{t("budgets.appliedMigration.loadFailed")}</p>;
  }
  if (!migration.data) {
    return <p className="pt-6 text-sm text-muted-foreground">{t("budgets.appliedMigration.loading")}</p>;
  }

  const { use_applied_budgets: mode, phase, live_workers: liveWorkers, workers_not_caught_up: behind } = migration.data;

  return (
    <Card className="mt-6 max-w-2xl">
      <CardHeader>
        <CardTitle>{t("budgets.appliedMigration.title")}</CardTitle>
        <CardDescription>{t("budgets.appliedMigration.description")}</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3 text-sm">
        <div className="flex items-center gap-2">
          <span className="text-muted-foreground">{t("budgets.appliedMigration.modeLabel")}</span>
          <Badge variant={mode === "on" ? "default" : "secondary"}>{t(`budgets.appliedMigration.mode.${mode}`)}</Badge>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-muted-foreground">{t("budgets.appliedMigration.phaseLabel")}</span>
          <span>{t(`budgets.appliedMigration.phase.${phase}`)}</span>
        </div>
        <p className="text-muted-foreground">
          {behind > 0
            ? t("budgets.appliedMigration.workersBehind", { behind, live: liveWorkers })
            : t("budgets.appliedMigration.workersCaughtUp", { live: liveWorkers })}
        </p>
        {mode === "rolled_back" && phase !== "done" && (
          <p className="text-muted-foreground">{t("budgets.appliedMigration.rollbackRunning")}</p>
        )}
      </CardContent>
      <CardFooter className="gap-2">
        {nextModes(migration.data).map((target) => (
          <AlertDialog key={target}>
            <AlertDialogTrigger
              render={<Button variant={target === "on" ? "default" : "outline"} disabled={setMode.isPending} />}
            >
              {t(`budgets.appliedMigration.action.${target}`)}
            </AlertDialogTrigger>
            <AlertDialogContent>
              <AlertDialogHeader>
                <AlertDialogTitle>{t(`budgets.appliedMigration.confirm.${target}.title`)}</AlertDialogTitle>
                <AlertDialogDescription>
                  {t(`budgets.appliedMigration.confirm.${target}.message`)}
                </AlertDialogDescription>
              </AlertDialogHeader>
              <AlertDialogFooter>
                <AlertDialogCancel>{t("budgets.appliedMigration.confirm.cancel")}</AlertDialogCancel>
                <AlertDialogAction onClick={() => handleSwitch(target)}>
                  {t(`budgets.appliedMigration.action.${target}`)}
                </AlertDialogAction>
              </AlertDialogFooter>
            </AlertDialogContent>
          </AlertDialog>
        ))}
      </CardFooter>
    </Card>
  );
};

export default AppliedBudgetsMigrationCard;
