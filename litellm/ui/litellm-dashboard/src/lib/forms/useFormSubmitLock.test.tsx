import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import * as React from "react";
import { describe, expect, it, vi } from "vitest";
import { z } from "zod";

import { useFormSubmitLock } from "./useFormSubmitLock";
import { useZodForm } from "./useZodForm";

const schema = z.object({
  name: z.string().min(1, "Enter a name"),
});

const LockedForm = ({ onSave }: { onSave: (values: z.output<typeof schema>) => Promise<void> }) => {
  const form = useZodForm(schema, { defaultValues: { name: "alpha" } });
  const { isSubmitting, onSubmit } = useFormSubmitLock(form, onSave);

  return (
    <form onSubmit={onSubmit} noValidate>
      <input aria-label="Name" {...form.register("name")} />
      <button type="submit" disabled={isSubmitting} aria-busy={isSubmitting}>
        {isSubmitting ? "Saving" : "Save"}
      </button>
    </form>
  );
};

describe("useFormSubmitLock", () => {
  it("blocks duplicate submissions from rapid clicks and Enter while a save is in flight", async () => {
    let resolveSave!: () => void;
    const onSave = vi.fn(
      () =>
        new Promise<void>((resolve) => {
          resolveSave = resolve;
        }),
    );

    render(<LockedForm onSave={onSave} />);
    const nameInput = screen.getByLabelText("Name");

    fireEvent.submit(nameInput);
    fireEvent.submit(nameInput);
    await Promise.resolve();
    fireEvent.submit(nameInput);

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("button", { name: "Saving" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Saving" })).toHaveAttribute("aria-busy", "true");

    resolveSave();
    await waitFor(() => expect(screen.getByRole("button", { name: "Save" })).toBeEnabled());
    expect(onSave).toHaveBeenCalledTimes(1);
  });

  it("releases the lock when client validation fails so the user can fix and resubmit", async () => {
    const user = userEvent.setup();
    const onSave = vi.fn().mockResolvedValue(undefined);

    render(<LockedForm onSave={onSave} />);
    const input = screen.getByLabelText("Name");
    await user.clear(input);
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(screen.getByRole("button", { name: "Save" })).toBeEnabled());
    expect(onSave).not.toHaveBeenCalled();

    fireEvent.change(input, { target: { value: "beta" } });
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1));
    expect(onSave).toHaveBeenCalledWith({ name: "beta" }, expect.anything());
  });
});
