import * as React from "react";
import { describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { renderWithProviders, screen } from "../../../../tests/test-utils";
import { FormFooter } from "./FormFooter";

describe("FormFooter", () => {
  it("renders Cancel and submit buttons and invokes onCancel when idle", async () => {
    const user = userEvent.setup();
    const onCancel = vi.fn();

    renderWithProviders(
      <form onSubmit={(event) => event.preventDefault()}>
        <FormFooter isSubmitting={false} cancelLabel="Cancel" onCancel={onCancel} submitLabel="Save Changes" />
      </form>,
    );

    const cancelButton = screen.getByRole("button", { name: "Cancel" });
    const submitButton = screen.getByRole("button", { name: "Save Changes" });

    expect(cancelButton).toBeEnabled();
    expect(submitButton).toBeEnabled();
    expect(submitButton).toHaveAttribute("type", "submit");

    await user.click(cancelButton);
    expect(onCancel).toHaveBeenCalledTimes(1);
  });

  it("disables both Cancel and submit while submitting and shows submittingLabel", () => {
    renderWithProviders(
      <form onSubmit={(event) => event.preventDefault()}>
        <FormFooter
          isSubmitting
          cancelLabel="Cancel"
          onCancel={vi.fn()}
          submitLabel="Save Changes"
          submittingLabel="Saving..."
          savedMessage="Saved"
        />
      </form>,
    );

    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    const submitButton = screen.getByRole("button", { name: /saving/i });
    expect(submitButton).toBeDisabled();
    expect(submitButton).toHaveAttribute("aria-busy", "true");
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
  });

  it("renders inline saved confirmation for in-page forms when idle", () => {
    renderWithProviders(
      <form onSubmit={(event) => event.preventDefault()}>
        <FormFooter isSubmitting={false} submitLabel="Save" savedMessage="Saved" />
      </form>,
    );

    expect(screen.queryByRole("button", { name: "Cancel" })).not.toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Saved");
  });
});
