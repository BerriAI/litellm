import { TriangleAlert } from "lucide-react";
import { useTranslation } from "react-i18next";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import { StatusBadge, type StatusTone } from "@/components/shared/table_cells/status_badge";
import { Button } from "@/components/ui/button";
import type { Failure, stateKey } from "./changeRequests";

export function ChangeValue(props: { value: unknown } | { json: string }) {
  return (
    <pre className="max-h-64 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap break-all">
      {"json" in props ? props.json : JSON.stringify(props.value, null, 2)}
    </pre>
  );
}

const TONES: Record<ReturnType<typeof stateKey>, StatusTone> = {
  "state.proposed": "warning",
  "state.rejected": "error",
  "state.withdrawn": "neutral",
  "state.deployed": "success",
  "state.live": "success",
  "state.wasLive": "neutral",
};

export function StateBadge({ state }: { state: ReturnType<typeof stateKey> }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return <StatusBadge tone={TONES[state]} label={t(state)} />;
}

const WITH_REASON: readonly Failure["code"][] = [
  "invalid_field",
  "review_required",
  "restore_refused",
  "team_changed",
  "failed",
];

type ChangeErrorProps = { failure: Failure; action?: { label: "reload" | "retry" | "checked"; run: () => void } };

export function ChangeError({ failure, action }: ChangeErrorProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return (
    <Alert variant="error" className="w-full">
      <TriangleAlert />
      <AlertDescription className="grid justify-items-start gap-2 break-words">
        <span>{t(`refusal.${failure.code}`, { field: failure.field ?? t("aSetting") })}</span>
        {WITH_REASON.includes(failure.code) && <span className="text-xs">{failure.message}</span>}
        {action && (
          <Button type="button" variant="outline" size="sm" className="text-foreground" onClick={action.run}>
            {t(action.label)}
          </Button>
        )}
      </AlertDescription>
    </Alert>
  );
}
