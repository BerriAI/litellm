"use client";

import type { DynamicToolUIPart } from "ai";
import { CheckCircleIcon, ChevronDownIcon, ClockIcon, WrenchIcon, XCircleIcon } from "lucide-react";
import type { ComponentProps, ReactNode } from "react";
import { useTranslation } from "react-i18next";

import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { cn } from "@/lib/cva.config";

// Adapted from AI Elements (https://ai-sdk.dev/elements/components/tool). Calls show their name and status only;
// parameters and results are not rendered.

export type ToolProps = ComponentProps<typeof Collapsible>;

export const Tool = ({ className, ...props }: ToolProps) => (
  <Collapsible className={cn("not-prose w-full", className)} {...props} />
);

export const ToolStatus = ({ state }: { state: DynamicToolUIPart["state"] }) => {
  const { t } = useTranslation();
  if (state === "output-available")
    return (
      <span className="inline-flex items-center gap-1">
        <CheckCircleIcon aria-hidden className="size-3.5 text-green-600" />
        {t("conversationChat.toolDone")}
      </span>
    );
  if (state === "output-error" || state === "output-denied")
    return (
      <span className="inline-flex items-center gap-1">
        <XCircleIcon aria-hidden className="size-3.5 text-red-600" />
        {t("conversationChat.toolFailed")}
      </span>
    );
  return (
    <span className="inline-flex items-center gap-1">
      <ClockIcon aria-hidden className="size-3.5 animate-pulse" />
      {t("conversationChat.toolRunning")}
    </span>
  );
};

export type ToolCallProps = ComponentProps<"div"> & {
  title: string;
  state: DynamicToolUIPart["state"];
  icon?: ReactNode;
};

/** One call's name and status, shown on its own or inside a group's ToolContent. */
export const ToolCall = ({ className, title, state, icon, ...props }: ToolCallProps) => (
  <div className={cn("flex items-center gap-2 text-xs", className)} role="status" {...props}>
    {icon ?? <WrenchIcon aria-hidden className="size-4 text-muted-foreground" />}
    <span className="truncate font-medium">{title}</span>
    <ToolStatus state={state} />
  </div>
);

export type ToolHeaderProps = ComponentProps<typeof CollapsibleTrigger> & {
  title: string;
  icon?: ReactNode;
};

export const ToolHeader = ({ className, title, icon, ...props }: ToolHeaderProps) => (
  <CollapsibleTrigger className={cn("group flex items-center gap-2 text-xs", className)} {...props}>
    {icon ?? <WrenchIcon aria-hidden className="size-4 text-muted-foreground" />}
    <span className="font-medium">{title}</span>
    <ChevronDownIcon
      aria-hidden
      className="size-3.5 text-muted-foreground transition-transform group-data-[panel-open]:rotate-180"
    />
  </CollapsibleTrigger>
);

export type ToolContentProps = ComponentProps<typeof CollapsibleContent>;

export const ToolContent = ({ className, ...props }: ToolContentProps) => (
  <CollapsibleContent className={cn("text-popover-foreground outline-none", className)} {...props} />
);
