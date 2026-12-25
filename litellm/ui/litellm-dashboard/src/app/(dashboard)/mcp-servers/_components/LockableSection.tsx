import { createContext, useContext, type ReactNode, type SyntheticEvent } from "react";

import { cn } from "@/lib/cva.config";

import { EVERY_GROUP, type EditGroup } from "./mcpAccess";

// Open by default: today's forms have no provider, and the server decides what a save may change anyway.
const EditableGroupsContext = createContext<ReadonlySet<EditGroup>>(EVERY_GROUP);

export const EditableGroupsProvider = EditableGroupsContext.Provider;

export const useCanEdit = (group: EditGroup): boolean => useContext(EditableGroupsContext).has(group);

interface LockableSectionProps {
  readonly group: EditGroup;
  readonly children: ReactNode;
  readonly className?: string;
}

const ignore = (event: SyntheticEvent) => event.stopPropagation();

// Links and tooltips change nothing, so the keyboard keeps reaching them.
const READ_ONLY = 'a[href], [data-slot="tooltip-trigger"]';

const refuseFocus = (event: SyntheticEvent) => {
  const target = event.target as HTMLElement;
  if (!target.closest(READ_ONLY)) target.blur();
};

// `disabled` does not reach controls drawn as other elements, such as switches, and these can mount late.
const disableCustomControls = (section: HTMLElement | null) => {
  if (!section) return;
  const before = new Map<Element, string>();
  const disable = () =>
    section.querySelectorAll("[tabindex]").forEach((control) => {
      if (control.closest(READ_ONLY)) return;
      const tabIndex = control.getAttribute("tabindex") ?? "-1";
      if (!before.has(control)) before.set(control, tabIndex);
      if (tabIndex !== "-1") control.setAttribute("tabindex", "-1");
      if (control.hasAttribute("role")) control.setAttribute("aria-disabled", "true");
    });
  disable();
  const observer = new MutationObserver(disable);
  observer.observe(section, { subtree: true, childList: true, attributeFilter: ["tabindex"] });
  return () => {
    observer.disconnect();
    before.forEach((tabIndex, control) => {
      control.setAttribute("tabindex", tabIndex);
      control.removeAttribute("aria-disabled");
    });
  };
};

export const LockableSection = ({ group, children, className }: LockableSectionProps) => {
  const editable = useContext(EditableGroupsContext);
  const canEdit = editable.has(group);
  // Nobody who may change everything gets an element here, as even a `contents` one changes the spacing around it.
  if (editable === EVERY_GROUP) return <>{children}</>;
  // One element whether locked or not, so a change of lock keeps what the fields inside hold.
  // Not `inert`, which would also hide the values from screen readers.
  return (
    <fieldset
      disabled={!canEdit}
      ref={canEdit ? undefined : disableCustomControls}
      className={cn("w-full min-w-0", className, !canEdit && "opacity-60")}
      onClickCapture={canEdit ? undefined : ignore}
      onChangeCapture={canEdit ? undefined : ignore}
      onFocusCapture={canEdit ? undefined : refuseFocus}
    >
      <EditableGroupsProvider value={canEdit ? editable : EVERY_GROUP}>{children}</EditableGroupsProvider>
    </fieldset>
  );
};
