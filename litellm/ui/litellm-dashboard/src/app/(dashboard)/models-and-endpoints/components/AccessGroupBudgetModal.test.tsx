import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "@/../tests/test-utils";
import { ApiError } from "@/lib/http/client";
import type { ModelAccessGroup } from "@/app/(dashboard)/hooks/modelAccessGroups/useModelAccessGroups";
import type { SetModelAccessGroupBudgetParams } from "@/app/(dashboard)/hooks/modelAccessGroups/useSetModelAccessGroupBudget";
import AccessGroupBudgetModal from "./AccessGroupBudgetModal";

const FREE_GROUP: ModelAccessGroup = {
  access_group: "shared",
  model_names: ["shared-nano"],
  deployment_count: 2,
  spend: 0,
  budget: null,
};

const renderModal = (
  overrides: Partial<{
    accessGroup: ModelAccessGroup | null;
    isSaving: boolean;
    onCancel: () => void;
    onSubmit: (params: SetModelAccessGroupBudgetParams) => void | Promise<void>;
  }> = {},
) => {
  const onCancel = overrides.onCancel ?? vi.fn();
  const onSubmit = overrides.onSubmit ?? vi.fn();
  renderWithProviders(
    <AccessGroupBudgetModal
      accessGroup={overrides.accessGroup !== undefined ? overrides.accessGroup : FREE_GROUP}
      isSaving={overrides.isSaving ?? false}
      onCancel={onCancel}
      onSubmit={onSubmit}
    />,
  );
  return { onCancel, onSubmit };
};

describe("AccessGroupBudgetModal", () => {
  it("focuses max_budget and shows inline error when submitted with all fields blank", async () => {
    const user = userEvent.setup();
    const { onSubmit } = renderModal();

    await user.click(screen.getByRole("button", { name: "Save Budget" }));

    expect(await screen.findByText(/Set at least one of max budget/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Max Budget/)).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByLabelText(/Max Budget/)).toHaveFocus();
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("validates negative budget on blur and clears the error once fixed", async () => {
    const user = userEvent.setup();
    renderModal();

    const maxBudget = screen.getByLabelText(/Max Budget/);
    fireEvent.change(maxBudget, { target: { value: "-5" } });
    await user.click(maxBudget);
    await user.tab();

    expect(await screen.findByText("Enter a budget of 0 or greater")).toBeInTheDocument();
    expect(maxBudget).toHaveAttribute("aria-invalid", "true");

    fireEvent.change(maxBudget, { target: { value: "10" } });
    await waitFor(() => {
      expect(screen.queryByText("Enter a budget of 0 or greater")).not.toBeInTheDocument();
    });
  });

  it("shows server errors inline in FormErrorAlert and keeps user input intact", async () => {
    const user = userEvent.setup();
    const onSubmit = vi
      .fn()
      .mockRejectedValueOnce(new ApiError("Access group not found", 404, { detail: "Access group not found" }));
    const { onCancel } = renderModal({ onSubmit });

    const maxBudget = screen.getByLabelText(/Max Budget/);
    fireEvent.change(maxBudget, { target: { value: "25" } });
    await user.click(screen.getByRole("button", { name: "Save Budget" }));

    expect(await screen.findByText("Access group not found")).toBeInTheDocument();
    expect(onCancel).not.toHaveBeenCalled();
    expect(maxBudget).toHaveValue(25);
  });

  it("maps 422 field errors onto soft_budget and moves focus there", async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn().mockRejectedValueOnce(
      new ApiError("Validation error", 422, {
        detail: [{ loc: ["body", "soft_budget"], msg: "Soft budget must be less than max budget" }],
      }),
    );
    renderModal({ onSubmit });

    fireEvent.change(screen.getByLabelText(/Max Budget/), { target: { value: "10" } });
    const softBudget = screen.getByLabelText(/Soft Budget/);
    fireEvent.change(softBudget, { target: { value: "20" } });
    await user.click(screen.getByRole("button", { name: "Save Budget" }));

    expect(await screen.findByText("Soft budget must be less than max budget")).toBeInTheDocument();
    expect(softBudget).toHaveAttribute("aria-invalid", "true");
    expect(softBudget).toHaveFocus();
  });

  it("locks submit, disables cancel, and hides close button while request is in flight", async () => {
    const user = userEvent.setup();
    let resolveSubmit!: () => void;
    const onSubmit = vi.fn(
      () =>
        new Promise<void>((resolve) => {
          resolveSubmit = resolve;
        }),
    );
    renderModal({ onSubmit });

    fireEvent.change(screen.getByLabelText(/Max Budget/), { target: { value: "15" } });
    await user.click(screen.getByRole("button", { name: "Save Budget" }));

    await waitFor(() => expect(screen.getByRole("button", { name: /Saving/i })).toBeDisabled());
    expect(screen.getByRole("button", { name: /Saving/i })).toHaveAttribute("aria-busy", "true");
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: /close/i })).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Saving/i }));
    expect(onSubmit).toHaveBeenCalledTimes(1);

    resolveSubmit();
    await waitFor(() => expect(screen.getByRole("button", { name: "Save Budget" })).toBeEnabled());
  });
});
