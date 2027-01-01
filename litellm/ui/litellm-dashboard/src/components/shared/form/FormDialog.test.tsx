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

  const pressCloseFromField = async (keepFocusOnButtonPress?: boolean) => {
    const user = userEvent.setup();
    const onOpenChange = vi.fn();
    renderWithProviders(
      <FormDialog open onOpenChange={onOpenChange} keepFocusOnButtonPress={keepFocusOnButtonPress} title="Edit Item">
        <input aria-label="Name" />
      </FormDialog>,
    );
    await user.click(screen.getByLabelText("Name"));
    const closeButton = screen.getByRole("button", { name: /close/i });
    await user.pointer({ keys: "[MouseLeft>]", target: closeButton });
    const release = () => user.pointer({ keys: "[/MouseLeft]", target: closeButton });
    return { onOpenChange, release };
  };

  it("keeps the field focused while a button is pressed when keepFocusOnButtonPress is set", async () => {
    const { onOpenChange, release } = await pressCloseFromField(true);
    expect(screen.getByLabelText("Name")).toHaveFocus();

    await release();
    expect(onOpenChange).toHaveBeenCalledWith(false);
  });

  it("moves focus to the pressed button by default", async () => {
    await pressCloseFromField();
    expect(screen.getByLabelText("Name")).not.toHaveFocus();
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
