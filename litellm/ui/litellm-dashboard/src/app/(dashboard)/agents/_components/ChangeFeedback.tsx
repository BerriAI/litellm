import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import type { changeFailure } from "./changeRequests";
import { stringifyChangeJson } from "./changeJson";

export function ChangeValue(props: { value: unknown } | { json: string }) {
  return (
    <pre className="max-h-64 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap break-all">
      {"json" in props ? props.json : stringifyChangeJson(props.value, null, 2)}
    </pre>
  );
}

type ErrorProps = {
  error: ReturnType<typeof changeFailure>;
  onReload?: () => void;
};

export function ChangeError({ error, onReload }: ErrorProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return (
    <>
      <div role="alert" className="rounded-md border border-destructive p-3 text-destructive">
        {error.uncertain ? t("uncertain") : error.detail?.message ?? t("failed")}
        {error.detail?.field && <p className="break-all">{error.detail.field}</p>}
        {error.detail?.current_version != null && <p>{t("current", { version: error.detail.current_version })}</p>}
      </div>
      {onReload && (
        <Button type="button" variant="outline" onClick={onReload}>
          {t("reload")}
        </Button>
      )}
    </>
  );
}
