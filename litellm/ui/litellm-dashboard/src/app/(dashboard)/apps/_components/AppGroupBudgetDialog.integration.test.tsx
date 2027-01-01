import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { toast } from "sonner";
import { fireEvent, renderWithProviders, screen, testQueryClient, waitFor } from "../../../../../tests/test-utils";
import AppGroupBudgetDialog from "./AppGroupBudgetDialog";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const requests: Array<{ method: string; path: string; body: unknown }> = [];
let rejectSave = false;
let holdSave: (() => void) | null = null;
let saveHoldPromise: Promise<void> | null = null;
const onClose = vi.fn();

beforeEach(() => {
  requests.length = 0;
  rejectSave = false;
  holdSave = null;
  saveHoldPromise = null;
  onClose.mockClear();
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
      if (url.pathname === "/management/v1/apps/definition") {
        return Response.json({ resource_type: null });
      }
      if (url.pathname === "/management/v1/app_group_budget_groups") {
        return Response.json({ default_budget_template_id: null, default_budgets: [] });
      }
      if (url.pathname === "/management/v1/app_budget_groups") {
        return Response.json({ default_budget_template_id: null, default_budgets: [] });
      }
      if (url.pathname === "/management/v1/access_groups/resource_types") {
        return Response.json({ resource_types: [] });
      }
      if (url.pathname === "/management/v1/apps") {
        return Response.json({ apps: [] });
      }
      if (url.pathname === "/management/v1/app_groups" && request.method === "POST") {
        requests.push({ method: request.method, path: url.pathname, body: await request.json() });
        if (saveHoldPromise) await saveHoldPromise;
        if (rejectSave) {
          return Response.json({ detail: "Group name already exists." }, { status: 409 });
        }
        return Response.json({ app_group_id: "group-1", name: "Core Apps" }, { status: 201 });
      }
      throw new Error(`Unexpected request ${request.method} ${url.pathname}`);
    }),
  );
});

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
});

describe("AppGroupBudgetDialog", () => {
  it("shows an inline field error when group name is blank without sending a request", async () => {
    renderWithProviders(<AppGroupBudgetDialog target={{ kind: "group" }} onClose={onClose} />);

    const saveButton = await screen.findByRole("button", { name: "Save changes" });
    fireEvent.click(saveButton);

    const nameInput = screen.getByLabelText("Group name");
    await waitFor(() => expect(nameInput).toHaveAttribute("aria-invalid", "true"));
    expect(screen.getByRole("alert")).toHaveTextContent("Enter a group name.");
    expect(requests).toHaveLength(0);
  });

  it("renders server errors inline and preserves entered values", async () => {
    rejectSave = true;
    renderWithProviders(<AppGroupBudgetDialog target={{ kind: "group" }} onClose={onClose} />);

    const nameInput = await screen.findByLabelText("Group name");
    fireEvent.change(nameInput, { target: { value: "Core Apps" } });
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Group name already exists.");
    expect(nameInput).toHaveValue("Core Apps");
    expect(onClose).not.toHaveBeenCalled();
  });

  it("locks duplicate submissions and blocks Cancel and Escape while saving", async () => {
    saveHoldPromise = new Promise<void>((resolve) => {
      holdSave = resolve;
    });
    renderWithProviders(<AppGroupBudgetDialog target={{ kind: "group" }} onClose={onClose} />);

    const nameInput = await screen.findByLabelText("Group name");
    fireEvent.change(nameInput, { target: { value: "Core Apps" } });
    const saveButton = screen.getByRole("button", { name: "Save changes" });
    fireEvent.click(saveButton);
    fireEvent.click(saveButton);

    const busySubmit = await screen.findByRole("button", { name: "Saving…" });
    expect(busySubmit).toBeDisabled();
    expect(busySubmit).toHaveAttribute("aria-busy", "true");
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape" });
    expect(onClose).not.toHaveBeenCalled();
    expect(requests).toHaveLength(1);

    holdSave?.();
    await waitFor(() => expect(onClose).toHaveBeenCalledOnce());
    expect(toast.success).toHaveBeenCalledOnce();
  });
});
