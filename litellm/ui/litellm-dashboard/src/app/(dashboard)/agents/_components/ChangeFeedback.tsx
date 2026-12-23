import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import type { Failure } from "./changeRequests";

export function ChangeValue(props: { value: unknown } | { json: string }) {
  return (
    <pre className="max-h-64 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap break-all">
      {"json" in props ? props.json : JSON.stringify(props.value, null, 2)}
    </pre>
  );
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
    <div role="alert" className="grid gap-2 rounded-md border border-destructive p-3 break-words text-destructive">
      <p>{t(`refusal.${failure.code}`, { field: failure.field ?? t("aSetting") })}</p>
      {WITH_REASON.includes(failure.code) && <p className="text-xs">{failure.message}</p>}
      {action && (
        <Button type="button" variant="outline" className="w-fit" onClick={action.run}>
          {t(action.label)}
        </Button>
      )}
    </div>
  );
}
