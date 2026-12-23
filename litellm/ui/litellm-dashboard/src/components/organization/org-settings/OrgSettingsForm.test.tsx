import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React from "react";
import { describe, expect, it, vi, type Mock } from "vitest";

vi.mock("@/components/ModelSelect/ModelSelect", () => ({
  ModelSelect: ({ onChange }: { onChange: (values: string[]) => void }) => (
    <button type="button" onClick={() => onChange([])}>
      clear-models
    </button>
  ),
}));
vi.mock("@/components/vector_store_management/VectorStoreSelector", () => ({
  __esModule: true,
  default: ({ onChange }: { onChange: (values: string[]) => void }) => (
    <button type="button" onClick={() => onChange(["vs-2"])}>
      set-vector-stores
    </button>
  ),
}));
vi.mock("@/components/mcp_server_management/MCPServerSelector", () => ({
  __esModule: true,
  default: ({
    value,
    onChange,
  }: {
    value?: { servers: string[]; accessGroups: string[]; toolsets?: string[] };
    onChange: (values: { servers: string[]; accessGroups: string[]; toolsets: string[] }) => void;
  }) => (
    <button
      type="button"
      onClick={() =>
        onChange({ servers: ["srv-2"], accessGroups: value?.accessGroups ?? [], toolsets: value?.toolsets ?? [] })
      }
    >
      set-mcp
    </button>
  ),
}));

import { organizationKeys } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import type { Organization } from "@/components/networking";
import { toast } from "@/lib/toast";

import { OrgS3LoggingSection } from "./OrgS3LoggingSection";
import { OrgSettingsForm } from "./OrgSettingsForm";
import type { PatchOrganization } from "./useOrgPatch";

const org: Organization = {
  organization_id: "org-1",
  organization_alias: "acme",
  budget_id: "budget-1",
  metadata: {},
  models: ["gpt-5.2"],
  spend: 0,
  model_spend: {},
  created_at: "2026-01-01T00:00:00Z",
  created_by: "admin",
  updated_at: "2026-01-01T00:00:00Z",
  updated_by: "admin",
  litellm_budget_table: { max_budget: 100, budget_duration: "30d", tpm_limit: 1000, rpm_limit: 50 },
  teams: null,
  users: null,
  members: null,
  object_permission: {
    object_permission_id: "op-1",
    mcp_servers: ["srv-1"],
    mcp_access_groups: [],
    vector_stores: ["vs-1"],
  },
};

const renderForm = (overrides?: { patchOrganization?: Mock; onSaved?: () => void; org?: Organization }) => {
  const patchOrganization = overrides?.patchOrganization ?? vi.fn().mockResolvedValue({});
  const onSaved = overrides?.onSaved ?? vi.fn();
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={queryClient}>
      <OrgSettingsForm
        org={overrides?.org ?? org}
        accessToken="token"
        onCancel={vi.fn()}
        onSaved={onSaved}
        patchOrganization={patchOrganization}
      />
    </QueryClientProvider>,
  );
  return { patchOrganization, onSaved };
};

describe("OrgSettingsForm", () => {
  it("disables Save while the form is pristine", () => {
    renderForm();

    expect(screen.getByRole("button", { name: "Save Changes" })).toBeDisabled();
  });

  it("sends only the edited field", async () => {
    const user = userEvent.setup();
    const { patchOrganization } = renderForm();

    await user.clear(screen.getByLabelText("Organization Name"));
    fireEvent.change(screen.getByLabelText("Organization Name"), { target: { value: "acme-2" } });
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    expect(patchOrganization).toHaveBeenCalledWith("org-1", { organization_alias: "acme-2" });
  });

  it("saves a sub-cent max budget the browser would veto under a 0.01 step", async () => {
    const user = userEvent.setup();
    const { patchOrganization } = renderForm();

    const budget: HTMLInputElement = screen.getByLabelText("Max Budget (USD)");
    await user.clear(budget);
    fireEvent.change(budget, { target: { value: "0.001" } });

    // jsdom never blocks the submit itself, so assert the constraint the real browser
    // enforces before handleSubmit ever runs
    expect(budget.checkValidity()).toBe(true);

    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    expect(patchOrganization).toHaveBeenCalledWith("org-1", { max_budget: 0.001 });
  });

  it("sends null when a limit is cleared", async () => {
    const user = userEvent.setup();
    const { patchOrganization } = renderForm();

    await user.clear(screen.getByLabelText("Tokens per minute Limit (TPM)"));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    expect(patchOrganization).toHaveBeenCalledWith("org-1", { tpm_limit: null });
  });

  it("sends models as [] when the selector is cleared", async () => {
    const user = userEvent.setup();
    const { patchOrganization } = renderForm();

    await user.click(screen.getByRole("button", { name: "clear-models" }));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    expect(patchOrganization).toHaveBeenCalledWith("org-1", { models: [] });
  });

  it("wraps a vector store change in object_permission without mcp keys", async () => {
    const user = userEvent.setup();
    const { patchOrganization } = renderForm();

    await user.click(screen.getByRole("button", { name: "set-vector-stores" }));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    expect(patchOrganization).toHaveBeenCalledWith("org-1", {
      object_permission: { vector_stores: ["vs-2"] },
    });
  });

  it("wraps an mcp change in object_permission with all three mcp keys", async () => {
    const user = userEvent.setup();
    const { patchOrganization } = renderForm();

    await user.click(screen.getByRole("button", { name: "set-mcp" }));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    expect(patchOrganization).toHaveBeenCalledWith("org-1", {
      object_permission: { mcp_servers: ["srv-2"], mcp_access_groups: [], mcp_toolsets: [] },
    });
  });

  it("preserves existing toolsets when only the servers change", async () => {
    const user = userEvent.setup();
    const orgWithToolsets: Organization = {
      ...org,
      object_permission: { ...org.object_permission!, mcp_toolsets: ["ts-1"] },
    };
    const { patchOrganization } = renderForm({ org: orgWithToolsets });

    await user.click(screen.getByRole("button", { name: "set-mcp" }));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    expect(patchOrganization).toHaveBeenCalledWith("org-1", {
      object_permission: { mcp_servers: ["srv-2"], mcp_access_groups: [], mcp_toolsets: ["ts-1"] },
    });
  });

  it("does not send a patch when an edit is reverted to the original value", async () => {
    const user = userEvent.setup();
    renderForm();

    const alias = screen.getByLabelText("Organization Name");
    await user.clear(alias);
    fireEvent.change(alias, { target: { value: "acme" } });

    await waitFor(() => expect(screen.getByRole("button", { name: "Save Changes" })).toBeDisabled());
  });

  it("blocks submit and shows an error for invalid metadata JSON", async () => {
    const user = userEvent.setup();
    const { patchOrganization } = renderForm();

    fireEvent.change(screen.getByLabelText("Metadata"), { target: { value: "not json" } });
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Metadata must be a valid JSON object");
    expect(patchOrganization).not.toHaveBeenCalled();
  });

  it("shows the error and keeps the view open when the patch fails", async () => {
    const user = userEvent.setup();
    const fromError = vi.spyOn(toast, "fromError");
    const onSaved = vi.fn();
    const { patchOrganization } = renderForm({
      patchOrganization: vi.fn().mockRejectedValue(new Error("boom")),
      onSaved,
    });

    await user.clear(screen.getByLabelText("Organization Name"));
    fireEvent.change(screen.getByLabelText("Organization Name"), { target: { value: "acme-2" } });
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(fromError).toHaveBeenCalledWith("boom"));
    expect(onSaved).not.toHaveBeenCalled();
  });

  it("calls onSaved after a successful patch", async () => {
    const user = userEvent.setup();
    const onSaved = vi.fn();
    renderForm({ onSaved });

    await user.clear(screen.getByLabelText("Requests per minute Limit (RPM)"));
    fireEvent.change(screen.getByLabelText("Requests per minute Limit (RPM)"), { target: { value: "75" } });
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(onSaved).toHaveBeenCalledTimes(1));
  });

  describe("with a stored S3 logging destination", () => {
    const s3 = { callback_name: "s3_v2", callback_type: "success", callback_vars: { s3_bucket_name: "org-logs" } };
    const orgWithS3: Organization = { ...org, metadata: { cost_center: "eng", logging: [s3] } };

    it("leaves the destination out of the metadata box and keeps it when metadata is saved", async () => {
      const user = userEvent.setup();
      const { patchOrganization } = renderForm({ org: orgWithS3 });

      const metadata = screen.getByLabelText<HTMLTextAreaElement>("Metadata");
      expect(JSON.parse(metadata.value)).toEqual({ cost_center: "eng" });
      fireEvent.change(metadata, { target: { value: '{"cost_center": "ops"}' } });
      await user.click(screen.getByRole("button", { name: "Save Changes" }));

      await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
      expect(patchOrganization).toHaveBeenCalledWith("org-1", { metadata: { cost_center: "ops", logging: [s3] } });
    });

    it("rejects logging typed into the metadata box", async () => {
      const user = userEvent.setup();
      const { patchOrganization } = renderForm({ org: orgWithS3 });

      fireEvent.change(screen.getByLabelText("Metadata"), {
        target: { value: JSON.stringify({ logging: [{ ...s3, callback_vars: { s3_bucket_name: "other" } }] }) },
      });
      await user.click(screen.getByRole("button", { name: "Save Changes" }));

      expect(await screen.findByRole("alert")).toHaveTextContent(
        "Set logging in the S3 Logging section, not in metadata",
      );
      expect(patchOrganization).not.toHaveBeenCalled();
    });
  });

  describe("next to the S3 Logging section", () => {
    const BothEditors = ({
      loadOrg,
      patchOrganization,
    }: {
      loadOrg: () => Promise<Organization>;
      patchOrganization: PatchOrganization;
    }) => {
      const { data } = useQuery({ queryKey: organizationKeys.detail("org-1"), queryFn: loadOrg });
      return data ? (
        <>
          <OrgSettingsForm
            org={data}
            accessToken="token"
            onCancel={vi.fn()}
            onSaved={vi.fn()}
            patchOrganization={patchOrganization}
          />
          <OrgS3LoggingSection org={data} canEdit patchOrganization={patchOrganization} />
        </>
      ) : null;
    };

    const renderBoth = async () => {
      const saved: Organization[] = [{ ...org, metadata: { cost_center: "eng" } }];
      const latest = () => saved[saved.length - 1];
      const loadOrg = vi.fn().mockRejectedValue(new Error("refresh failed")).mockResolvedValueOnce(latest());
      const patchOrganization: PatchOrganization = async (_id, body) => {
        saved.push({ ...latest(), ...(body.metadata !== undefined && { metadata: body.metadata ?? {} }) });
      };
      const user = userEvent.setup();
      render(
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <BothEditors loadOrg={loadOrg} patchOrganization={patchOrganization} />
        </QueryClientProvider>,
      );
      await user.click(await screen.findByRole("button", { name: "Edit S3 Logging" }));
      await user.click(screen.getByRole("button", { name: "Add S3 Bucket" }));
      fireEvent.change(screen.getByLabelText("Bucket"), { target: { value: "org-logs" } });
      return { saved, latest, saveButtons: () => screen.getAllByRole("button", { name: "Save Changes" }) };
    };
    const savedS3 = {
      callback_name: "s3_v2",
      callback_type: "success_and_failure",
      callback_vars: { s3_bucket_name: "org-logs" },
    };

    it.each([
      ["settings first", [0, 1]],
      ["S3 first", [1, 0]],
    ])(
      "keeps both changes when they are saved back to back and the page fails to refresh: %s",
      async (_name, order) => {
        const { saved, latest, saveButtons } = await renderBoth();
        fireEvent.change(screen.getByLabelText("Metadata"), { target: { value: '{"cost_center": "ops"}' } });

        const buttons = saveButtons();
        order.forEach((index) => fireEvent.click(buttons[index]));

        await waitFor(() => expect(saved).toHaveLength(3));
        expect(latest().metadata).toEqual({ cost_center: "ops", logging: [savedS3] });
      },
    );

    it("keeps the other metadata when the bucket is saved right after a rename", async () => {
      const { saved, latest, saveButtons } = await renderBoth();
      fireEvent.change(screen.getByLabelText("Organization Name"), { target: { value: "acme-2" } });

      saveButtons().forEach((button) => fireEvent.click(button));

      await waitFor(() => expect(saved).toHaveLength(3));
      expect(latest().metadata).toEqual({ cost_center: "eng", logging: [savedS3] });
    });
  });
});
