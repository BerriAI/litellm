import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { toast } from "sonner";
import { fireEvent, renderWithProviders, screen, testQueryClient, waitFor } from "../../../../../tests/test-utils";
import { AppOrganizationBudgetDialog } from "./AppOrganizationBudgetDialog";
import type { App } from "./appForms";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const requests: Array<{ method: string; path: string; body: unknown }> = [];
let rejectSave = false;
let customOverrideBudget = false;
let holdSave: (() => void) | null = null;
let saveHoldPromise: Promise<void> | null = null;
const onClose = vi.fn();

const sampleApp: App = {
  app_id: "app-1",
  alias: "Coding Assistant",
  resource_id: "res-1",
  resource_type: "team",
  auto_create_customers: false,
  created_at: "2026-01-01T00:00:00Z",
  created_by: "admin",
  updated_at: "2026-01-01T00:00:00Z",
  updated_by: "admin",
  spend: 0,
};

beforeEach(() => {
  requests.length = 0;
  rejectSave = false;
  customOverrideBudget = false;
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
      if (url.pathname === "/management/v1/apps/app-1" && request.method === "GET") {
        return Response.json(sampleApp);
      }
      if (url.pathname === "/management/v1/apps/app-1/customer_organizations/org-1" && request.method === "GET") {
        const association = {
          app_id: "app-1",
          customer_org_id: "org-1",
          budget_id: null,
          budget: customOverrideBudget ? { max_budget: 50, budget_duration: "30d" } : null,
        };
        return Response.json(association);
      }
      if (
        url.pathname === "/management/v1/app_budget_groups" ||
        url.pathname === "/management/v1/app_customer_organization_budget_groups"
      ) {
        return Response.json({ default_budget_template_id: null, default_budgets: [], legacy_budgets: [] });
      }
      if (url.pathname === "/management/v1/apps/app-1/customer_organizations/org-1" && request.method === "PUT") {
        requests.push({ method: request.method, path: url.pathname, body: await request.json() });
        if (saveHoldPromise) await saveHoldPromise;
        if (rejectSave) {
          return Response.json({ detail: "Failed to save organization app budget." }, { status: 500 });
        }
        return Response.json({ app_id: "app-1", customer_org_id: "org-1", budget_id: null });
      }
      throw new Error(`Unexpected request ${request.method} ${url.pathname}`);
    }),
  );
});

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
});

describe("AppOrganizationBudgetDialog", () => {
  it("marks invalid custom budget input with aria-invalid and aria-describedby without sending a request", async () => {
    customOverrideBudget = true;
    renderWithProviders(
      <AppOrganizationBudgetDialog app={sampleApp} organizationId="org-1" organizationAlias="Acme" onClose={onClose} />,
    );

    const budgetInput = await screen.findByRole("spinbutton", { name: "Max Budget (USD)" });
    fireEvent.change(budgetInput, { target: { value: "-10" } });
    fireEvent.click(screen.getByRole("button", { name: "Save app budget" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveAttribute("id", "org-app-budget-error");
    expect(budgetInput).toHaveAttribute("aria-invalid", "true");
    expect(budgetInput).toHaveAttribute("aria-describedby", "org-app-budget-error");
    expect(requests).toHaveLength(0);
  });

  it("renders server errors inline without closing the dialog", async () => {
    rejectSave = true;
    renderWithProviders(
      <AppOrganizationBudgetDialog app={sampleApp} organizationId="org-1" organizationAlias="Acme" onClose={onClose} />,
    );

    const saveButton = await screen.findByRole("button", { name: "Save app budget" });
    fireEvent.click(saveButton);

    expect(await screen.findByRole("alert")).toHaveTextContent("Failed to save organization app budget.");
    expect(onClose).not.toHaveBeenCalled();
  });

  it("locks duplicate submissions and blocks Cancel and Escape while saving", async () => {
    saveHoldPromise = new Promise<void>((resolve) => {
      holdSave = resolve;
    });
    renderWithProviders(
      <AppOrganizationBudgetDialog app={sampleApp} organizationId="org-1" organizationAlias="Acme" onClose={onClose} />,
    );

    const saveButton = await screen.findByRole("button", { name: "Save app budget" });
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
