/**
 * SimpleToolCallBlock - Simple tool call display without copy button
 * Used in compact/tree views
 */

import { useTranslation } from "react-i18next";
import { cn } from "@/lib/cva.config";
import { ToolCall } from "./prettyMessagesTypes";

interface SimpleToolCallBlockProps {
  tool: ToolCall;
  compact?: boolean;
}

export function SimpleToolCallBlock({ tool, compact = false }: SimpleToolCallBlockProps) {
  const { t } = useTranslation();
  return (
    <div
      className={cn(
        "relative mt-2 wrap-anywhere rounded-md border border-border bg-muted font-mono text-xs",
        compact ? "px-2.5 py-1.5" : "px-3.5 py-2.5",
      )}
    >
      <div className="absolute -top-2 left-3 rounded-[3px] border border-border bg-background px-1.5 text-[10px] text-muted-foreground">
        {tool.response ? "web_search_call" : t("logs.detail.toolCall.badge")}
      </div>

      <span className="mb-1.5 block text-[13px] font-semibold">{tool.name}</span>

      {Object.keys(tool.arguments).length > 0 && (
        <div>
          {Object.entries(tool.arguments).map(([key, value]) => (
            <div key={key} className="mb-0.5">
              <span className="text-xs text-muted-foreground">{key}: </span>
              <span className="text-xs">{JSON.stringify(value)}</span>
            </div>
          ))}
        </div>
      )}
      {tool.response && Object.keys(tool.response).length > 0 && (
        <div className="mt-2 border-t pt-2">
          <span className="text-muted-foreground">{t("logs.detail.requestResponse.response")}</span>
          <pre className="max-h-64 overflow-auto whitespace-pre-wrap wrap-anywhere">
            {JSON.stringify(tool.response, null, 2)}
          </pre>
        </div>
      )}
    </div>
  );
}
