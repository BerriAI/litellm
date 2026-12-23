import type { ReactNode } from "react";

export function NavLeafLabel({ label, secondary }: { label: ReactNode; secondary?: string }) {
  return (
    <span className="flex-1 truncate group-data-[collapsible=icon]:hidden">
      {label}
      {secondary && (
        <>
          {" "}
          <span className="ml-1 text-xs font-normal text-muted-foreground">{secondary}</span>
        </>
      )}
    </span>
  );
}
