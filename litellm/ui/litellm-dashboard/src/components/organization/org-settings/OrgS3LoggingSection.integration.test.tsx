import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React from "react";
import { describe, expect, it, vi, type Mock } from "vitest";

import type { Organization } from "@/components/networking";

import { renderWithProviders } from "../../../../tests/test-utils";
import { OrgS3LoggingSection } from "./OrgS3LoggingSection";

const langfuse = { callback_name: "langfuse", callback_type: "success", callback_vars: { langfuse_host: "h" } };
const s3 = {
  callback_name: "s3_v2",
  callback_type: "success_and_failure",
  callback_vars: { s3_bucket_name: "org-logs", s3_region_name: "eu-west-1" },
};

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
const orgWithS3: Organization = { ...org, metadata: { cost_center: "eng", logging: [s3] } };
const orgWithLangfuse: Organization = { ...org, metadata: { cost_center: "eng", logging: [langfuse] } };

const renderSection = (overrides?: { org?: Organization; canEdit?: boolean; patchOrganization?: Mock }) => {
  const patchOrganization = overrides?.patchOrganization ?? vi.fn().mockResolvedValue({});
  renderWithProviders(
    <OrgS3LoggingSection
      org={overrides?.org ?? org}
      canEdit={overrides?.canEdit ?? true}
      patchOrganization={patchOrganization}
    />,
  );
  return { patchOrganization, user: userEvent.setup() };
};

const type = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });

describe("OrgS3LoggingSection", () => {
  it("saves a new destination next to the other metadata", async () => {
    const { patchOrganization, user } = renderSection();

    await user.click(screen.getByRole("button", { name: "Edit S3 Logging" }));
    await user.click(screen.getByRole("button", { name: "Add S3 Bucket" }));
    type("Bucket", "org-logs");
    type("Region", "us-east-1");
    type("Prefix", "litellm");
    type("Role ARN", "arn:aws:iam::123456789012:role/logs");
    type("Session Name", "org-session");
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    expect(patchOrganization).toHaveBeenCalledWith("org-1", {
      metadata: {
        cost_center: "eng",
        logging: [
          {
            callback_name: "s3_v2",
            callback_type: "success_and_failure",
            callback_vars: {
              s3_bucket_name: "org-logs",
              s3_region_name: "us-east-1",
              s3_path: "litellm",
              s3_aws_role_name: "arn:aws:iam::123456789012:role/logs",
              s3_aws_session_name: "org-session",
            },
          },
        ],
      },
    });
    expect(await screen.findByRole("button", { name: "Edit S3 Logging" })).toBeInTheDocument();
  });

  it.each([
    ["no bucket", ""],
    ["only spaces as the bucket", "   "],
  ])("refuses an entry with %s", async (_name, bucket) => {
    const { patchOrganization, user } = renderSection();

    await user.click(screen.getByRole("button", { name: "Edit S3 Logging" }));
    await user.click(screen.getByRole("button", { name: "Add S3 Bucket" }));
    type("Bucket", bucket);
    type("Region", "us-east-1");
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Enter a bucket name");
    expect(patchOrganization).not.toHaveBeenCalled();
  });

  it("changes one field of a destination that was set through the API", async () => {
    const { patchOrganization, user } = renderSection({ org: orgWithS3 });

    await user.click(screen.getByRole("button", { name: "Edit S3 Logging" }));
    expect(screen.getByLabelText("Bucket")).toHaveValue("org-logs");
    type("Region", "");
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    expect(patchOrganization).toHaveBeenCalledWith("org-1", {
      metadata: {
        cost_center: "eng",
        logging: [{ ...s3, callback_vars: { s3_bucket_name: "org-logs" } }],
      },
    });
  });

  it("removes the destination and keeps the other metadata", async () => {
    const { patchOrganization, user } = renderSection({ org: orgWithS3 });

    await user.click(screen.getByRole("button", { name: "Edit S3 Logging" }));
    await user.click(screen.getByRole("button", { name: "Remove" }));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    expect(patchOrganization).toHaveBeenCalledWith("org-1", { metadata: { cost_center: "eng" } });
  });

  it("offers a single destination with no integration or event choice", async () => {
    const { user } = renderSection({ org: orgWithS3 });

    await user.click(screen.getByRole("button", { name: "Edit S3 Logging" }));

    expect(screen.queryByRole("button", { name: "Add S3 Bucket" })).not.toBeInTheDocument();
    expect(screen.queryByRole("combobox")).not.toBeInTheDocument();
  });

  it("shows the proxy's error in the section, keeps the typed values and can be saved again", async () => {
    const error = "Invalid organization metadata.logging entry, callback_vars.s3_path: '..' is not allowed";
    const patchOrganization = vi.fn().mockRejectedValueOnce(new Error(error)).mockResolvedValueOnce({});
    const { user } = renderSection({ patchOrganization });

    await user.click(screen.getByRole("button", { name: "Edit S3 Logging" }));
    await user.click(screen.getByRole("button", { name: "Add S3 Bucket" }));
    type("Bucket", "org-logs");
    type("Prefix", "a/../b");
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(error);
    expect(screen.getByLabelText("Bucket")).toHaveValue("org-logs");

    type("Prefix", "b");
    await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    expect(await screen.findByRole("button", { name: "Edit S3 Logging" })).toBeInTheDocument();
    expect(patchOrganization).toHaveBeenCalledTimes(2);
  });

  it.each([
    ["success", /^Logs successful requests only/],
    ["failure", /^Logs failed requests only/],
    ["success_and_failure", undefined],
  ])(
    "keeps the stored event type %s when another field changes, and says when it is not both",
    async (stored, note) => {
      const storedS3 = { ...s3, callback_type: stored };
      const { patchOrganization, user } = renderSection({
        org: { ...org, metadata: { cost_center: "eng", logging: [storedS3] } },
      });
      const expectNote = () =>
        note
          ? expect(screen.getByText(note)).toBeInTheDocument()
          : expect(screen.queryByText(/requests only/)).not.toBeInTheDocument();
      expectNote();

      await user.click(screen.getByRole("button", { name: "Edit S3 Logging" }));
      expectNote();
      type("Prefix", "litellm");
      await user.click(screen.getByRole("button", { name: "Save Changes" }));

      await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
      expect(patchOrganization).toHaveBeenCalledWith("org-1", {
        metadata: {
          cost_center: "eng",
          logging: [{ ...storedS3, callback_vars: { ...s3.callback_vars, s3_path: "litellm" } }],
        },
      });
    },
  );

  it("shows an unsupported entry that was stored before and saves the bucket in its place once it is removed", async () => {
    const { patchOrganization, user } = renderSection({ org: orgWithLangfuse });
    expect(screen.getByText("langfuse")).toBeInTheDocument();
    expect(screen.getByText(/^Not used/)).toBeInTheDocument();
    expect(screen.queryByText("h")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Edit S3 Logging" }));
    expect(screen.getByText("langfuse Configuration")).toBeInTheDocument();
    expect(screen.getByText(/Organizations only support an S3 bucket here/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Remove" }));
    await user.click(screen.getByRole("button", { name: "Add S3 Bucket" }));
    type("Bucket", "org-logs");
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    expect(patchOrganization).toHaveBeenCalledWith("org-1", {
      metadata: { cost_center: "eng", logging: [{ ...s3, callback_vars: { s3_bucket_name: "org-logs" } }] },
    });
  });

  it("marks an entry that only carries the bucket's display name as not used", () => {
    renderSection({ org: { ...org, metadata: { logging: [{ ...s3, callback_name: "Amazon S3" }] } }, canEdit: false });

    expect(screen.getByText(/^Not used/)).toBeInTheDocument();
    expect(screen.queryByText("org-logs")).not.toBeInTheDocument();
  });

  it("does not drop an unsupported entry the admin left in place", async () => {
    const { patchOrganization, user } = renderSection({ org: orgWithLangfuse });

    await user.click(screen.getByRole("button", { name: "Edit S3 Logging" }));
    await user.click(screen.getByRole("button", { name: "Add S3 Bucket" }));
    type("Bucket", "org-logs");
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchOrganization).toHaveBeenCalledTimes(1));
    expect(patchOrganization).toHaveBeenCalledWith("org-1", {
      metadata: { cost_center: "eng", logging: [langfuse, { ...s3, callback_vars: { s3_bucket_name: "org-logs" } }] },
    });
  });

  it("shows the destination without an edit button to someone who cannot edit it", () => {
    renderSection({ org: orgWithS3, canEdit: false });

    expect(screen.getByText("org-logs")).toBeInTheDocument();
    expect(screen.getByText("eu-west-1")).toBeInTheDocument();
    expect(screen.queryByText(/^Not used/)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Edit S3 Logging" })).not.toBeInTheDocument();
  });

  it("says when no bucket is set", () => {
    renderSection({ canEdit: false });

    expect(screen.getByText("No S3 bucket configured")).toBeInTheDocument();
  });
});
