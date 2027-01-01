import * as React from "react";
import { describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { renderWithProviders, screen } from "../../../../tests/test-utils";
import { FormDialog } from "./FormDialog";

describe("FormDialog", () => {
  it("calls onReset and closes on Escape and close button when idle", async () => {
    const user = userEvent.setup();
    const onOpenChange = vi.fn();
    const onReset = vi.fn();

    renderWithProviders(
      <FormDialog open onOpenChange={onOpenChange} onReset={onReset} title="Edit Item">
        <div>Form body</div>
      </FormDialog>,
    );

    expect(screen.getByRole("button", { name: /close/i })).toBeInTheDocument();
    await user.keyboard("{Escape}");

    expect(onReset).toHaveBeenCalledTimes(1);
    expect(onOpenChange).toHaveBeenCalledWith(false);
  });

  it("blocks Escape dismissal and hides the close button while submitting", async () => {
    const user = userEvent.setup();
    const onOpenChange = vi.fn();
    const onReset = vi.fn();

    renderWithProviders(
      <FormDialog open onOpenChange={onOpenChange} onReset={onReset} isSubmitting title="Edit Item">
        <div>Form body</div>
      </FormDialog>,
    );

    expect(screen.queryByRole("button", { name: /close/i })).not.toBeInTheDocument();
    await user.keyboard("{Escape}");

    expect(onReset).not.toHaveBeenCalled();
    expect(onOpenChange).not.toHaveBeenCalled();
  });

  it("does not render dialog content when closed", () => {
    renderWithProviders(
      <FormDialog open={false} onOpenChange={vi.fn()} title="Edit Item">
        <div>Form body</div>
      </FormDialog>,
    );

    expect(screen.queryByText("Edit Item")).not.toBeInTheDocument();
  });
});
