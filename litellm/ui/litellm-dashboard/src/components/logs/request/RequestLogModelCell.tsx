import { useTranslation } from "react-i18next";

import { CellTooltip } from "@/components/shared/table_cells";
import { Badge } from "@/components/ui/badge";

import type { LogEntry } from "../types";

export function RequestLogModelCell({ log, logo }: { log: LogEntry; logo?: string }) {
  const { t } = useTranslation();
  const sessionModels = log.session_models ?? [];
  const actualModel = log.model || sessionModels[0] || "";
  const deployment = log.wildcard_deployment || log.model_group || actualModel;
  const otherModels = sessionModels.filter((model) => model !== actualModel);
  const models = [...new Set([deployment, actualModel, ...otherModels].filter(Boolean))];
  if (models.length === 0) return <span className="text-muted-foreground">-</span>;

  return (
    <div className="flex min-w-0 items-center">
      <CellTooltip
        content={
          <div className="flex max-w-[280px] flex-col gap-0.5">
            {models.map((model) => (
              <span key={model}>{model}</span>
            ))}
            {log.session_models_truncated === true && (
              <span className="text-muted-foreground">{t("logs.request.columns.moreModelsNotShown")}</span>
            )}
          </div>
        }
        trigger={
          <span className="inline-flex min-w-0 items-center gap-1.5">
            {logo && (
              <img
                src={logo}
                alt=""
                className="size-4 shrink-0"
                onError={(event) => {
                  event.currentTarget.style.display = "none";
                }}
              />
            )}
            <span className="flex min-w-0 max-w-[22ch] flex-col">
              <span className="truncate">{deployment}</span>
              {actualModel && actualModel !== deployment && (
                <span className="truncate text-xs text-muted-foreground">{actualModel}</span>
              )}
            </span>
            {otherModels.length > 0 && (
              <Badge variant="outline" className="text-muted-foreground">
                +{otherModels.length}
              </Badge>
            )}
          </span>
        }
      />
    </div>
  );
}
