import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React from "react";
import { describe, expect, it, vi } from "vitest";

vi.mock("@/components/ModelSelect/ModelSelect", () => ({ ModelSelect: () => null }));
vi.mock("@/components/vector_store_management/VectorStoreSelector", () => ({ __esModule: true, default: () => null }));
vi.mock("@/components/mcp_server_management/MCPServerSelector", () => ({ __esModule: true, default: () => null }));

import { organizationKeys } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import type { Organization } from "@/components/networking";

import { OrgS3LoggingSection } from "./OrgS3LoggingSection";
import { OrgSettingsForm } from "./OrgSettingsForm";
import type { PatchOrganization } from "./useOrgPatch";

const org: Organization = {
  organization_id: "org-1",
  organization_alias: "acme",
  budget_id: "budget-1",
  metadata: { cost_center: "eng" },
  models: [],
  spend: 0,
  model_spend: {},
  created_at: "2026-01-01T00:00:00Z",
  created_by: "admin",
  updated_at: "2026-01-01T00:00:00Z",
  updated_by: "admin",
  litellm_budget_table: {},
  teams: null,
  users: null,
  members: null,
};

describe("useOrgPatch with both organization editors on the page", () => {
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
    const saved: Organization[] = [org];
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
  ])("keeps both changes when they are saved back to back and the page fails to refresh: %s", async (_name, order) => {
    const { saved, latest, saveButtons } = await renderBoth();
    fireEvent.change(screen.getByLabelText("Metadata"), { target: { value: '{"cost_center": "ops"}' } });

    const buttons = saveButtons();
    order.forEach((index) => fireEvent.click(buttons[index]));

    await waitFor(() => expect(saved).toHaveLength(3));
    expect(latest().metadata).toEqual({ cost_center: "ops", logging: [savedS3] });
  });

  it("keeps the other metadata when the bucket is saved right after a rename", async () => {
    const { saved, latest, saveButtons } = await renderBoth();
    fireEvent.change(screen.getByLabelText("Organization Name"), { target: { value: "acme-2" } });

    saveButtons().forEach((button) => fireEvent.click(button));

    await waitFor(() => expect(saved).toHaveLength(3));
    expect(latest().metadata).toEqual({ cost_center: "eng", logging: [savedS3] });
  });
});
