import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { toast } from "sonner";
import { fireEvent, renderWithProviders, screen, testQueryClient, waitFor } from "../../../../../tests/test-utils";
import EditCustomerDialog from "./EditCustomerDialog";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const updates: unknown[] = [];
let rejectUpdate = false;
let holdUpdate: (() => void) | null = null;
let updateHoldPromise: Promise<void> | null = null;
const onSaved = vi.fn();

const customer = {
  user_id: "cust-1",
  alias: "Acme Corp",
  max_budget: 100,
  blocked: false,
  spend: 0,
};

function Harness() {
  const [open, setOpen] = useState(true);
  return (
    <>
      <button onClick={() => setOpen(true)}>Open edit</button>
      <EditCustomerDialog open={open} onOpenChange={setOpen} customer={customer} onSaved={onSaved} />
    </>
  );
}

beforeEach(() => {
  updates.length = 0;
  rejectUpdate = false;
  holdUpdate = null;
  updateHoldPromise = null;
  onSaved.mockClear();
  vi.mocked(toast.success).mockClear();
  vi.mocked(toast.error).mockClear();
  testQueryClient.clear();
  vi.stubGlobal(
    "fetch",
    vi.fn<typeof fetch>(async (input, init) => {
      const request = new Request(input, init);
      const url = new URL(request.url);
      if (url.pathname.endsWith("/.well-known/litellm-ui-config")) {
        return Response.json({ server_root_path: "", proxy_base_url: "", admin_ui_disabled: false });
      }
      if (url.pathname === "/customer/update" && request.method === "POST") {
        updates.push(await request.json());
        if (updateHoldPromise) await updateHoldPromise;
        if (rejectUpdate) {
          return Response.json({ detail: "Unable to update customer budget." }, { status: 400 });
        }
        return Response.json({ user_id: "cust-1", alias: "Acme Updated", max_budget: 250 });
      }
      throw new Error(`Unexpected request ${request.method} ${url.pathname}`);
    }),
  );
});

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
});

describe("EditCustomerDialog", () => {
  it("submits updated alias and budget, invalidates queries, and shows a success toast", async () => {
    const invalidateSpy = vi.spyOn(testQueryClient, "invalidateQueries");
    renderWithProviders(<Harness />);

    fireEvent.change(screen.getByLabelText("Alias"), { target: { value: "Acme Updated" } });
    fireEvent.change(screen.getByLabelText("Max Budget (USD)"), { target: { value: "250" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(onSaved).toHaveBeenCalledOnce());
    expect(updates).toEqual([{ user_id: "cust-1", alias: "Acme Updated", max_budget: 250, blocked: false }]);
    expect(toast.success).toHaveBeenCalledOnce();
    expect(invalidateSpy).toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("shows an inline field error for an invalid budget without sending a request", async () => {
    renderWithProviders(<Harness />);

    const budgetInput = screen.getByLabelText("Max Budget (USD)");
    fireEvent.change(budgetInput, { target: { value: "1.2.3" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(budgetInput).toHaveAttribute("aria-invalid", "true"));
    expect(screen.getByRole("alert")).toHaveTextContent("Enter budget amounts of zero or more.");
    expect(updates).toHaveLength(0);
  });

  it("renders server errors inline and preserves user input", async () => {
    rejectUpdate = true;
    renderWithProviders(<Harness />);

    fireEvent.change(screen.getByLabelText("Alias"), { target: { value: "Preserved Alias" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Unable to update customer budget.");
    expect(screen.getByLabelText("Alias")).toHaveValue("Preserved Alias");
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(onSaved).not.toHaveBeenCalled();
    expect(toast.error).not.toHaveBeenCalled();
  });

  it("locks duplicate submissions and blocks Cancel and Escape while saving", async () => {
    updateHoldPromise = new Promise<void>((resolve) => {
      holdUpdate = resolve;
    });
    renderWithProviders(<Harness />);

    fireEvent.change(screen.getByLabelText("Alias"), { target: { value: "Busy Alias" } });
    const submitButton = screen.getByRole("button", { name: "Save" });
    fireEvent.click(submitButton);
    fireEvent.click(submitButton);

    const busySubmit = await screen.findByRole("button", { name: "Saving…" });
    expect(busySubmit).toBeDisabled();
    expect(busySubmit).toHaveAttribute("aria-busy", "true");
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape" });
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(updates).toHaveLength(1);

    holdUpdate?.();
    await waitFor(() => expect(onSaved).toHaveBeenCalledOnce());
  });
});
