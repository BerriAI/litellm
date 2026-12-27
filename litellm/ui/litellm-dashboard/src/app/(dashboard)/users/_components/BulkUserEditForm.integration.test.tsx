import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { renderWithProviders } from "../../../../../tests/test-utils";
import { BulkUserEditForm } from "./BulkUserEditForm";

const setup = () => {
  const onSubmit = vi.fn();
  const onCancel = vi.fn();
  const blank = { user_role: "", models: [], max_budget: null, metadata: {} };
  const roles = {
    proxy_admin: { ui_label: "Admin", description: "" },
    internal_user: { ui_label: "User", description: "" },
  };
  renderWithProviders(
    <BulkUserEditForm
      userData={{ user_id: "bulk_edit", user_info: blank }}
      onCancel={onCancel}
      onSubmit={onSubmit}
      userRole="Admin"
      userModels={["model-a"]}
      possibleUIRoles={roles}
    />,
  );
  const save = () => userEvent.click(screen.getByRole("button", { name: "Save Changes" }));
  return { onSubmit, onCancel, save };
};
const unlimited = () => screen.getByRole("checkbox", { name: "Unlimited Budget" });
const budget = () => screen.getByRole("spinbutton", { name: /max budget/i });

describe("BulkUserEditForm", () => {
  it("offers only the fields that can be set for many users at once", () => {
    setup();
    expect(screen.getByLabelText("User Alias")).toBeInTheDocument();
    expect(screen.queryByLabelText("User ID")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Email")).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/tpm limit/i)).not.toBeInTheDocument();
  });

  it("submits a typed budget and shows an unset reset period as no change", async () => {
    const { onSubmit, save } = setup();
    expect(screen.getByRole("combobox", { name: "Reset Budget" })).toHaveTextContent("No change");
    await userEvent.click(unlimited());
    fireEvent.change(budget(), { target: { value: "12.5" } });
    await save();
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    expect(onSubmit.mock.calls[0][0]).toMatchObject({ max_budget: "12.5" });
    expect(onSubmit.mock.calls[0][0].budget_duration ?? null).toBeNull();
  });

  it("submits null and empties the input when Unlimited is ticked again", async () => {
    const { onSubmit, save } = setup();
    await userEvent.click(unlimited());
    fireEvent.change(budget(), { target: { value: "12.5" } });
    await userEvent.click(unlimited());
    expect(budget()).toBeDisabled();
    expect(budget()).toHaveValue(null);
    await save();
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    expect(onSubmit.mock.calls[0][0].max_budget).toBeNull();
  });

  it("asks for a budget when Unlimited is not ticked", async () => {
    const { onSubmit, save } = setup();
    await userEvent.click(unlimited());
    await save();
    expect(await screen.findByText("Please enter a budget or select Unlimited Budget")).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("submits metadata as an object, and nothing while it does not parse", async () => {
    const { onSubmit, save } = setup();
    vi.spyOn(console, "error").mockImplementation(() => {});
    fireEvent.change(screen.getByLabelText("Metadata"), { target: { value: '{"team"' } });
    await save();
    expect(onSubmit).not.toHaveBeenCalled();
    fireEvent.change(screen.getByLabelText("Metadata"), { target: { value: '{"team":"x"}' } });
    await save();
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    expect(onSubmit.mock.calls[0][0].metadata).toEqual({ team: "x" });
  });

  it("calls onCancel", async () => {
    const { onCancel } = setup();
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(onCancel).toHaveBeenCalledTimes(1);
  });
});
