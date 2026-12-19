import { createContext, useContext, type MouseEvent, type ReactNode } from "react";

import { cn } from "@/lib/cva.config";

import { EVERY_GROUP, type EditGroup } from "./mcpAccess";

const EditableGroupsContext = createContext<ReadonlySet<EditGroup>>(EVERY_GROUP);

export const EditableGroupsProvider = EditableGroupsContext.Provider;

export const useCanEdit = (group: EditGroup): boolean => useContext(EditableGroupsContext).has(group);

interface LockableSectionProps {
  readonly group: EditGroup;
  readonly className?: string;
  readonly children: ReactNode;
}

export const LockableSection = ({ group, className, children }: LockableSectionProps) => {
  const canEdit = useCanEdit(group);
  if (canEdit) return className === undefined ? <>{children}</> : <div className={className}>{children}</div>;
  // `disabled` reaches only native form controls. Switches and icons are not, so their clicks stop here.
  const stopClick = (event: MouseEvent) => event.stopPropagation();
  return (
    <fieldset disabled onClickCapture={stopClick} className={cn("min-w-0 opacity-60", className)}>
      <EditableGroupsProvider value={EVERY_GROUP}>{children}</EditableGroupsProvider>
    </fieldset>
  );
};
