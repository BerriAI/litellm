import type { Dispatch, SetStateAction } from "react";
import { useTranslation } from "react-i18next";

import { Alert, AlertAction, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";

type AlertsLoad = { failed: boolean; attempt: number };

export function AlertsLoadFailedNotice({ setAlertsLoad }: { setAlertsLoad: Dispatch<SetStateAction<AlertsLoad>> }) {
  const { t } = useTranslation();
  return (
    <Alert variant="destructive" className="my-2">
      <AlertDescription>{t("loggingAndAlerts.alertTypes.loadFailed")}</AlertDescription>
      <AlertAction>
        <Button
          type="button"
          size="xs"
          variant="outline"
          onClick={() => setAlertsLoad((load) => ({ failed: false, attempt: load.attempt + 1 }))}
        >
          {t("loggingAndAlerts.alertTypes.retryLoad")}
        </Button>
      </AlertAction>
    </Alert>
  );
}
