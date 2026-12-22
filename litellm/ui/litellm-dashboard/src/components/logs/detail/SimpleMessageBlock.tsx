/**
 * SimpleMessageBlock - Simple message display without collapsing
 * Used for messages in tree view and last user message
 */

import { useTranslation } from "react-i18next";
import { cn } from "@/lib/cva.config";
import { ToolCall } from "./prettyMessagesTypes";
import { SimpleToolCallBlock } from "./SimpleToolCallBlock";

interface SimpleMessageBlockProps {
  label: string;
  content?: string;
  commentary?: string;
  toolCalls?: ToolCall[];
  isCompact?: boolean;
}

export function SimpleMessageBlock({
  label,
  content,
  commentary,
  toolCalls,
  isCompact = false,
}: SimpleMessageBlockProps) {
  const { t } = useTranslation();
  // Don't show "null" for empty content
  const displayContent = content && content !== "null" && content.length > 0 ? content : null;
  const hasToolCalls = toolCalls && toolCalls.length > 0;

  // If no content and no tool calls, don't render
  if (!displayContent && !commentary && !hasToolCalls) {
    return null;
  }

  return (
    <div className={cn(isCompact && "mb-2")}>
      <span className="mb-[3px] block text-[10px] uppercase tracking-[0.5px] text-muted-foreground">{label}</span>

      {commentary && (
        <div className="mb-1.5 border-l-2 border-border pl-2 text-muted-foreground">
          <span className="block text-[10px] uppercase tracking-[0.5px]">
            {t("logs.detail.prettyMessages.commentaryLabel")}
          </span>
          <div className="whitespace-pre-wrap break-words text-[13px] leading-[1.7]">{commentary}</div>
        </div>
      )}

      {displayContent && (
        <div
          className={cn(
            "whitespace-pre-wrap break-words text-[13px] leading-[1.7] text-foreground",
            hasToolCalls && "mb-1.5",
          )}
        >
          {displayContent}
        </div>
      )}

      {/* Inline tool calls for assistant messages in history */}
      {hasToolCalls && (
        <div>
          {toolCalls.map((tc, index) => (
            <SimpleToolCallBlock key={tc.id || index} tool={tc} compact={isCompact} />
          ))}
        </div>
      )}
    </div>
  );
}
