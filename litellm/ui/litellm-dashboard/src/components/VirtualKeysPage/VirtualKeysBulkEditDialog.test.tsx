import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../tests/test-utils";
import { VirtualKeysBulkEditDialog } from "./VirtualKeysBulkEditDialog";

vi.mock("@/components/common_components/team_dropdown", () => ({
  default: ({
    id,
    ref,
    value,
    onChange,
    onBlur,
    disabled,
    ...aria
  }: {
    id?: string;
    ref?: React.Ref<HTMLInputElement>;
    value?: string | null;
    onChange?: (value: string | null) => void;
    onBlur?: () => void;
    disabled?: boolean;
  }) => (
    <input
      id={id}
      ref={ref}
      value={value ?? ""}
      onChange={(event) => onChange?.(event.target.value || null)}
      onBlur={onBlur}
      disabled={disabled}
      {...aria}
    />
  ),
}));

vi.mock("@/components/common_components/UserDropdown", () => ({
  default: ({
    id,
    ref,
    value,
    onChange,
    onBlur,
    disabled,
    ...aria
  }: {
    id?: string;
    ref?: React.Ref<HTMLInputElement>;
    value?: string | null;
    onChange?: (value: string | null) => void;
    onBlur?: () => void;
    disabled?: boolean;
  }) => (
    <input
      id={id}
      ref={ref}
      value={value ?? ""}
      onChange={(event) => onChange?.(event.target.value || null)}
      onBlur={onBlur}
      disabled={disabled}
      {...aria}
    />
  ),
}));

const targets = [
  { token: "key-1", key_alias: "prod-key-1" },
  { token: "key-2", key_alias: "prod-key-2" },
];

describe("VirtualKeysBulkEditDialog", () => {
  it("keeps Apply enabled and shows inline validation errors on empty submit", async () => {
    const onConfirm = vi.fn();
    const user = userEvent.setup();
    renderWithProviders(
      <VirtualKeysBulkEditDialog
        action="budget"
        targets={targets}
        pending={false}
        disabled={false}
        onCancel={vi.fn()}
        onConfirm={onConfirm}
      />,
    );

    expect(screen.queryByText("Enter a finite amount of 0 or more.")).not.toBeInTheDocument();
    const apply = screen.getByRole("button", { name: "Apply to 2 keys" });
    expect(apply).toBeEnabled();

    await user.click(apply);

    expect(await screen.findByText("Enter a finite amount of 0 or more.")).toBeInTheDocument();
    expect(screen.getByLabelText("Budget per key (USD)")).toHaveFocus();
    expect(onConfirm).not.toHaveBeenCalled();
  });

  it("validates required team selection and focuses the control on submit", async () => {
    const onConfirm = vi.fn();
    const user = userEvent.setup();
    renderWithProviders(
      <VirtualKeysBulkEditDialog
        action="team"
        targets={targets}
        pending={false}
        disabled={false}
        onCancel={vi.fn()}
        onConfirm={onConfirm}
      />,
    );

    await user.click(screen.getByRole("button", { name: "Apply to 2 keys" }));

    expect(await screen.findByText("Select a team.")).toBeInTheDocument();
    expect(screen.getByLabelText("Team")).toHaveFocus();
    expect(onConfirm).not.toHaveBeenCalled();
  });

  it("locks duplicate submissions, blocks Cancel and Escape while pending, and surfaces server errors", async () => {
    let rejectConfirm!: (error: Error) => void;
    const onCancel = vi.fn();
    const onConfirm = vi.fn(
      () =>
        new Promise<void>((_, reject) => {
          rejectConfirm = reject;
        }),
    );
    const user = userEvent.setup();

    renderWithProviders(
      <VirtualKeysBulkEditDialog
        action="budget"
        targets={targets}
        pending={false}
        disabled={false}
        onCancel={onCancel}
        onConfirm={onConfirm}
      />,
    );

    fireEvent.change(screen.getByLabelText("Budget per key (USD)"), { target: { value: "25" } });
    const apply = screen.getByRole("button", { name: "Apply to 2 keys" });
    fireEvent.click(apply);
    fireEvent.click(apply);

    await waitFor(() => expect(onConfirm).toHaveBeenCalledTimes(1));
    expect(onConfirm).toHaveBeenCalledWith({ max_budget: 25, budget_duration: "30d" });
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    await user.keyboard("{Escape}");
    expect(onCancel).not.toHaveBeenCalled();

    rejectConfirm(new Error("Budget update rejected by proxy"));

    expect(await screen.findByRole("alert")).toHaveTextContent("Budget update rejected by proxy");
    expect(screen.getByLabelText("Budget per key (USD)")).toHaveValue(25);
    expect(screen.getByRole("button", { name: "Apply to 2 keys" })).toBeEnabled();
  });
});
