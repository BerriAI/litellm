import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { Switch } from "@/components/ui/switch";

import { EditableGroupsProvider, LockableSection } from "./LockableSection";
import type { EditGroup } from "./mcpAccess";

describe("LockableSection", () => {
  it.each([
    ["ignores", "limits", 0],
    ["passes on", "connection", 1],
  ] as const)("%s clicks on switches and icons for someone who may change %s", (_, group, calls) => {
    const onSwitch = vi.fn();
    const onIcon = vi.fn();
    render(
      <EditableGroupsProvider value={new Set<EditGroup>([group])}>
        <LockableSection group="connection">
          <Switch aria-label="Allow all keys" onCheckedChange={onSwitch} />
          <svg data-testid="remove" onClick={onIcon} />
        </LockableSection>
      </EditableGroupsProvider>,
    );

    fireEvent.click(screen.getByRole("switch", { name: "Allow all keys" }));
    fireEvent.click(screen.getByTestId("remove"));

    expect(onSwitch).toHaveBeenCalledTimes(calls);
    expect(onIcon).toHaveBeenCalledTimes(calls);
  });
});
