"use client";

import { Copy } from "lucide-react";
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/cva.config";
import { copyToClipboard } from "@/utils/dataUtils";

export function SectionLabel({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <h2 className={cn("font-mono text-xs font-medium uppercase tracking-wider text-foreground", className)}>
      {children}
    </h2>
  );
}

export function InstallBox({ command, label }: { command: string; label: string }) {
  const { t } = useTranslation();
  return (
    <div className="flex h-12 min-w-0 items-center gap-2 rounded-md bg-muted pl-4 pr-1.5 font-mono text-sm">
      <span aria-hidden="true" className="select-none text-muted-foreground">
        $
      </span>
      <code aria-label={label} className="min-w-0 flex-1 truncate text-foreground" title={command}>
        {command}
      </code>
      <Button
        variant="ghost"
        size="icon-sm"
        aria-label={t("skills.leaderboard.copyCommand")}
        className="text-muted-foreground"
        onClick={() => void copyToClipboard(command, t("skills.leaderboard.commandCopied"))}
      >
        <Copy />
      </Button>
    </div>
  );
}
