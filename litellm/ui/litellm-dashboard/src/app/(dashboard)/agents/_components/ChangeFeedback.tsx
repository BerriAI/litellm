import { ChevronRight, TriangleAlert } from "lucide-react";
import { useTranslation } from "react-i18next";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import { StatusBadge, type StatusTone } from "@/components/shared/table_cells/status_badge";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import type { Failure, stateKey } from "./changeRequests";

// Characters that draw nothing or look like a plain space. The selector that styles an emoji stays with its emoji.
export const HIDDEN =
  /(?<!\p{Extended_Pictographic})[\uFE0E\uFE0F]|(?![\uFE0E\uFE0F\n ])[\p{C}\p{Z}\p{Default_Ignorable_Code_Point}\u2800]/gu;

export const withHiddenShown = (json: string) =>
  json.replace(HIDDEN, (char) =>
    char
      .split("")
      .map((unit) => `\\u${unit.charCodeAt(0).toString(16).padStart(4, "0")}`)
      .join(""),
  );

export function ChangeValue(props: { value: unknown } | { json: string }) {
  return (
    <pre className="max-h-64 overflow-auto rounded-md bg-muted p-3 font-mono text-xs whitespace-pre-wrap break-words">
      {withHiddenShown("json" in props ? props.json : JSON.stringify(props.value, null, 2))}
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

export function Loading() {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return (
    <p role="status" className="flex items-center justify-center gap-2 py-6 text-muted-foreground">
      <UiLoadingSpinner className="size-4" />
      {t("loading")}
    </p>
  );
}

export function ChangeWarning({ children }: { children: string }) {
  return (
    <Alert variant="warning">
      <TriangleAlert />
      <AlertDescription>{children}</AlertDescription>
    </Alert>
  );
}

export function Fold(props: { title: string; defaultOpen: boolean; children: React.ReactNode }) {
  return (
    <Collapsible defaultOpen={props.defaultOpen} className="grid min-w-0 gap-2">
      <CollapsibleTrigger
        render={
          <Button type="button" variant="ghost" size="sm" className="-ml-2.5 w-fit aria-expanded:bg-transparent" />
        }
        className="[&_svg]:transition-transform data-panel-open:[&_svg]:rotate-90"
      >
        <ChevronRight />
        {props.title}
      </CollapsibleTrigger>
      <CollapsibleContent className="min-w-0">{props.children}</CollapsibleContent>
    </Collapsible>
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
