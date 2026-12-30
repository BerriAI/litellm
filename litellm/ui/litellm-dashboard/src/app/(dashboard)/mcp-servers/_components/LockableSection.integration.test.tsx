import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { MultiSelect } from "@/components/shared/MultiSelect";
import { PasswordInput } from "@/components/shared/PasswordInput";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { SimpleTooltip } from "@/components/ui/tooltip";

import { EditableGroupsProvider, LockableSection } from "./LockableSection";
import type { EditGroup } from "./mcpAccess";

const renderSection = (groups: readonly EditGroup[], { nested = false } = {}) => {
  const changed = vi.fn();
  const controls = (
    <>
      <Switch aria-label="switch" onCheckedChange={() => changed("switch")} />
      <Checkbox aria-label="checkbox" onCheckedChange={() => changed("checkbox")} />
      <Input aria-label="input" defaultValue="saved input" onChange={() => changed("input")} />
      <Textarea aria-label="textarea" defaultValue="saved textarea" onChange={() => changed("textarea")} />
      <PasswordInput aria-label="password" onChange={() => changed("password")} />
      <Select defaultValue="a" onValueChange={() => changed("select")}>
        <SelectTrigger aria-label="select">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="a">a</SelectItem>
          <SelectItem value="b">b</SelectItem>
        </SelectContent>
      </Select>
      <MultiSelect
        placeholder="multi"
        options={[{ label: "one", value: "1" }]}
        value={["1"]}
        onValueChange={() => changed("multi")}
      />
      <svg data-testid="icon" onClick={() => changed("icon")} />
    </>
  );
  render(
    <EditableGroupsProvider value={new Set(groups)}>
      <button type="button">before</button>
      <LockableSection group="connection">
        {nested ? <LockableSection group="limits">{controls}</LockableSection> : controls}
      </LockableSection>
      <button type="button">after</button>
    </EditableGroupsProvider>,
  );
  return changed;
};

const field = (role: string, name: string) => screen.getByRole(role, { name });

const operate = async () => {
  const user = userEvent.setup();
  await user.click(field("switch", "switch"));
  await user.click(field("checkbox", "checkbox"));
  for (const input of [field("textbox", "input"), field("textbox", "textarea"), screen.getByLabelText("password")]) {
    input.focus();
    await user.keyboard("x");
  }
  await user.click(screen.getByRole("button", { name: "Show password" }));
  await user.click(field("combobox", "multi"));
  await user.keyboard("{Backspace}");
  await user.click(screen.getByTestId("icon"));
  await user.click(field("combobox", "select"));
  await user.keyboard("{ArrowDown}{Enter}");
  return user;
};

const pressOnEach = async (user: ReturnType<typeof userEvent.setup>) => {
  const controls = [field("switch", "switch"), field("checkbox", "checkbox"), field("combobox", "select")];
  for (const control of controls) {
    control.focus();
    await user.keyboard(" ");
    await user.keyboard("{Enter}");
  }
};

describe("LockableSection", () => {
  it.each([
    ["locked", false],
    ["locked around a section the person may edit", true],
  ])("changes nothing by mouse, keyboard or script when %s", async (_, nested) => {
    const changed = renderSection(["limits"], { nested });

    const user = await operate();
    await pressOnEach(user);
    fireEvent.click(field("switch", "switch"));
    fireEvent.change(field("textbox", "input"), { target: { value: "scripted" } });
    fireEvent.change(field("textbox", "textarea"), { target: { value: "scripted" } });

    expect(changed).not.toHaveBeenCalled();
  });

  it("takes no focus and no tab stop when locked", async () => {
    renderSection([]);
    const user = userEvent.setup();

    for (const control of [field("switch", "switch"), field("checkbox", "checkbox"), field("textbox", "input")]) {
      control.focus();
      expect(control).not.toHaveFocus();
    }
    await user.click(field("switch", "switch"));
    expect(field("switch", "switch")).not.toHaveFocus();

    screen.getByRole("button", { name: "before" }).focus();
    await user.tab();
    expect(screen.getByRole("button", { name: "after" })).toHaveFocus();
  });

  it("keeps the values readable and says the controls are unavailable when locked", () => {
    renderSection([]);

    expect(field("textbox", "input")).toHaveValue("saved input");
    expect(field("textbox", "textarea")).toHaveValue("saved textarea");
    expect(field("combobox", "select")).toHaveTextContent("a");
    expect(screen.getByText("one")).toBeVisible();
    expect(field("switch", "switch")).toHaveAttribute("aria-disabled", "true");
    expect(field("checkbox", "checkbox")).toHaveAttribute("aria-disabled", "true");
  });

  it("disables a switch that appears after the section is locked", async () => {
    const Late = ({ shown }: { shown: boolean }) => (
      <EditableGroupsProvider value={new Set<EditGroup>()}>
        <LockableSection group="connection">{shown && <Switch aria-label="late" />}</LockableSection>
      </EditableGroupsProvider>
    );
    const { rerender } = render(<Late shown={false} />);
    rerender(<Late shown />);

    await waitFor(() => expect(field("switch", "late")).toHaveAttribute("aria-disabled", "true"));
    expect(field("switch", "late")).toHaveAttribute("tabindex", "-1");
  });

  it("leaves every control its own id and label when locked", () => {
    render(
      <EditableGroupsProvider value={new Set<EditGroup>()}>
        <LockableSection group="connection">
          <label htmlFor="first">First</label>
          <Switch id="first" />
          <label htmlFor="second">Second</label>
          <Switch id="second" />
        </LockableSection>
      </EditableGroupsProvider>,
    );

    expect(field("switch", "First")).not.toBe(field("switch", "Second"));
  });

  it("still lets the keyboard reach a link and a tooltip when locked", async () => {
    render(
      <EditableGroupsProvider value={new Set<EditGroup>()}>
        <LockableSection group="connection">
          <Switch aria-label="switch" />
          <a href="https://example.com/docs">docs</a>
          <SimpleTooltip content="why this is locked">
            <span tabIndex={0}>help</span>
          </SimpleTooltip>
        </LockableSection>
      </EditableGroupsProvider>,
    );
    const link = screen.getByRole("link", { name: "docs" });
    const help = screen.getByText("help");

    // user-event skips everything inside a disabled fieldset, links included, so focus moves directly.
    link.focus();
    expect(link).toHaveFocus();
    help.focus();
    expect(help).toHaveFocus();
    expect(help).toHaveAttribute("tabindex", "0");
    expect(await screen.findByText("why this is locked")).toBeVisible();

    field("switch", "switch").focus();
    expect(field("switch", "switch")).not.toHaveFocus();
  });

  it("keeps what was typed and gives the controls back when a section is locked and unlocked again", async () => {
    const Section = ({ groups }: { groups: readonly EditGroup[] }) => (
      <EditableGroupsProvider value={new Set(groups)}>
        <LockableSection group="connection">
          <Input aria-label="input" />
          <Switch aria-label="switch" />
        </LockableSection>
      </EditableGroupsProvider>
    );
    const { rerender } = render(<Section groups={["connection"]} />);
    fireEvent.change(field("textbox", "input"), { target: { value: "typed" } });

    rerender(<Section groups={[]} />);
    expect(field("textbox", "input")).toHaveValue("typed");
    expect(field("textbox", "input")).toBeDisabled();
    expect(field("switch", "switch")).toHaveAttribute("aria-disabled", "true");

    rerender(<Section groups={["connection"]} />);
    expect(field("textbox", "input")).toHaveValue("typed");
    expect(field("textbox", "input")).toBeEnabled();
    expect(field("switch", "switch")).not.toHaveAttribute("aria-disabled");
    await userEvent.setup().click(field("switch", "switch"));
    expect(field("switch", "switch")).toBeChecked();
  });

  it("says every radio is unavailable when locked, not only the selected one", () => {
    render(
      <EditableGroupsProvider value={new Set<EditGroup>()}>
        <LockableSection group="connection">
          <RadioGroup defaultValue="a">
            <RadioGroupItem value="a" aria-label="a" />
            <RadioGroupItem value="b" aria-label="b" />
          </RadioGroup>
        </LockableSection>
      </EditableGroupsProvider>,
    );

    expect(screen.getAllByRole("radio").map((radio) => radio.getAttribute("aria-disabled"))).toEqual(["true", "true"]);
  });

  it.each([
    ["no lock", false],
    ["a lock inside", true],
  ])("works as usual for someone who may edit, with %s", async (_, nested) => {
    const changed = renderSection(["connection", "limits"], { nested });

    await operate();

    expect(new Set(changed.mock.calls.map(([name]) => name))).toEqual(
      new Set(["switch", "checkbox", "input", "textarea", "password", "multi", "icon", "select"]),
    );
  });
});
