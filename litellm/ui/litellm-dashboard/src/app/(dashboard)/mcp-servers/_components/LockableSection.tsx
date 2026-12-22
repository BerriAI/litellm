import { createContext, useContext, type ReactNode, type SyntheticEvent } from "react";

import { cn } from "@/lib/cva.config";

import { EVERY_GROUP, type EditGroup } from "./mcpAccess";

// Open by default: today's forms have no provider, and the server decides what a save may change anyway.
const EditableGroupsContext = createContext<ReadonlySet<EditGroup>>(EVERY_GROUP);

export const EditableGroupsProvider = EditableGroupsContext.Provider;

export const useCanEdit = (group: EditGroup): boolean => useContext(EditableGroupsContext).has(group);

interface LockableSectionProps {
  readonly group: EditGroup;
  readonly className?: string;
  readonly children: ReactNode;
}

const ignore = (event: SyntheticEvent) => event.stopPropagation();

const refuseFocus = (event: SyntheticEvent) => (event.target as HTMLElement).blur();

// `disabled` does not reach controls drawn as other elements, such as switches, and these can mount late.
const disableCustomControls = (section: HTMLElement | null) => {
  if (!section) return;
  const disable = () =>
    section.querySelectorAll('[tabindex]:not([tabindex="-1"])').forEach((control) => {
      control.setAttribute("tabindex", "-1");
      if (control.hasAttribute("role")) control.setAttribute("aria-disabled", "true");
    });
  disable();
  const observer = new MutationObserver(disable);
  observer.observe(section, { subtree: true, childList: true, attributeFilter: ["tabindex"] });
  return () => observer.disconnect();
};

export const LockableSection = ({ group, className, children }: LockableSectionProps) => {
  const canEdit = useCanEdit(group);
  if (canEdit) return className === undefined ? <>{children}</> : <div className={className}>{children}</div>;
  // Not `inert`, which would also hide the values from screen readers.
  return (
    <fieldset
      disabled
      ref={disableCustomControls}
      className={cn("min-w-0 opacity-60", className)}
      onClickCapture={ignore}
      onChangeCapture={ignore}
      onFocusCapture={refuseFocus}
    >
      <EditableGroupsProvider value={EVERY_GROUP}>{children}</EditableGroupsProvider>
    </fieldset>
  );
};
