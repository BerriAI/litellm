import { ChevronRight } from "lucide-react";
import type { ReactNode } from "react";

export function SetupSection({
  title,
  description,
  children,
}: {
  title: string;
  description?: string;
  children: ReactNode;
}) {
  return (
    <details className="group/section border-t border-border">
      <summary className="flex cursor-pointer list-none items-center gap-2 py-3 text-sm font-medium [&::-webkit-details-marker]:hidden">
        <ChevronRight className="size-4 text-muted-foreground transition-transform group-open/section:rotate-90" />
        {title}
        {description && (
          <span className="ml-auto truncate text-xs font-normal text-muted-foreground">{description}</span>
        )}
      </summary>
      <div className="space-y-4 pb-3">{children}</div>
    </details>
  );
}
