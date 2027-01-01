import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ApiError } from "@/lib/http/client";
import type { components } from "@/lib/http/schema";
import { beforeEach, describe, expect, it, vi } from "vitest";

import CloudZeroUpdateModal from "./CloudZeroUpdateModal";
import { CloudZeroSettings } from "./types";

const mutateAsync = vi.fn();

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  __esModule: true,
  default: () => ({ accessToken: "test-token" }),
}));

vi.mock("@/app/(dashboard)/hooks/cloudzero/useCloudZeroSettings", () => ({
  useCloudZeroUpdateSettings: () => ({ mutateAsync }),
}));

const STORED_SETTINGS: CloudZeroSettings = {
  connection_id: "stored-connection-id",
  api_key_masked: "sk-cz-****last4",
  timezone: "Europe/Berlin",
  status: "Active",
};

const renderModal = (settings: CloudZeroSettings = STORED_SETTINGS, { onOk = vi.fn(), onCancel = vi.fn() } = {}) => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <CloudZeroUpdateModal open={true} onOk={onOk} onCancel={onCancel} settings={settings} />
    </QueryClientProvider>,
  );
};

const submittedPayload = (): components["schemas"]["CloudZeroSettingsUpdate"] => {
  expect(mutateAsync).toHaveBeenCalledTimes(1);
  return mutateAsync.mock.calls[0][0] as components["schemas"]["CloudZeroSettingsUpdate"];
};

describe("CloudZeroUpdateModal submit payload", () => {
  beforeEach(() => {
    mutateAsync.mockReset();
    mutateAsync.mockResolvedValue({ status: "success", message: "saved" });
  });

  it("seeds the stored connection id and timezone but never the stored key", () => {
    renderModal();

    expect(screen.getByLabelText("Connection ID")).toHaveValue("stored-connection-id");
    expect(screen.getByLabelText("Timezone")).toHaveValue("Europe/Berlin");
    expect(screen.getByLabelText("CloudZero API Key")).toHaveValue("");
  });

  it("omits api_key entirely when the key field is left untouched, preserving the stored secret", async () => {
    const user = userEvent.setup();
    renderModal();

    await user.click(screen.getByRole("button", { name: "Update" }));

    await vi.waitFor(() =>
      expect(submittedPayload()).toEqual({
        connection_id: "stored-connection-id",
        timezone: "Europe/Berlin",
      }),
    );
    expect("api_key" in submittedPayload()).toBe(false);
  });

  it("sends api_key only once the user types a replacement key", async () => {
    const user = userEvent.setup();
    renderModal();

    fireEvent.change(screen.getByLabelText("CloudZero API Key"), { target: { value: "cz-rotated-key" } });
    await user.click(screen.getByRole("button", { name: "Update" }));

    await vi.waitFor(() =>
      expect(submittedPayload()).toEqual({
        connection_id: "stored-connection-id",
        timezone: "Europe/Berlin",
        api_key: "cz-rotated-key",
      }),
    );
  });

  it("falls back to UTC when the stored timezone is cleared", async () => {
    const user = userEvent.setup();
    renderModal();

    await user.clear(screen.getByLabelText("Timezone"));
    await user.click(screen.getByRole("button", { name: "Update" }));

    await vi.waitFor(() =>
      expect(submittedPayload()).toEqual({
        connection_id: "stored-connection-id",
        timezone: "UTC",
      }),
    );
  });

  it("falls back to UTC when the stored settings carry no timezone", () => {
    renderModal({ ...STORED_SETTINGS, timezone: null });

    expect(screen.getByLabelText("Timezone")).toHaveValue("UTC");
  });

  it("reports a null connection id from the server as the required field, not as a type error", async () => {
    const user = userEvent.setup();
    renderModal({ ...STORED_SETTINGS, connection_id: null, timezone: null });

    await user.click(screen.getByRole("button", { name: "Update" }));

    expect(await screen.findByText("Enter your CloudZero connection ID")).toBeInTheDocument();
    expect(screen.queryByText(/expected string, received null/i)).not.toBeInTheDocument();
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("blocks submission when the connection id is cleared, and leaves the key optional", async () => {
    const user = userEvent.setup();
    renderModal();

    await user.clear(screen.getByLabelText("Connection ID"));
    await user.click(screen.getByRole("button", { name: "Update" }));

    expect(await screen.findByText("Enter your CloudZero connection ID")).toBeInTheDocument();
    expect(screen.queryByText("Enter your CloudZero API key")).not.toBeInTheDocument();
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("sends one request and blocks the submit button, Cancel, and Escape until it settles", async () => {
    const { promise, resolve } = Promise.withResolvers<void>();
    mutateAsync.mockReturnValue(promise);
    const onOk = vi.fn();
    const onCancel = vi.fn();
    const user = userEvent.setup();
    renderModal(STORED_SETTINGS, { onOk, onCancel });
    fireEvent.change(screen.getByLabelText("Connection ID"), { target: { value: "conn-42" } });

    await user.type(screen.getByLabelText("Connection ID"), "{Enter}");
    expect(await screen.findByRole("button", { name: "Updating..." })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: "Close" })).not.toBeInTheDocument();

    await user.type(screen.getByLabelText("Connection ID"), "{Enter}");
    await user.keyboard("{Escape}");
    expect(mutateAsync).toHaveBeenCalledTimes(1);
    expect(onCancel).not.toHaveBeenCalled();

    resolve();
    await vi.waitFor(() => expect(onOk).toHaveBeenCalledTimes(1));
  });

  it("keeps the edits and shows a rejected save inside the form", async () => {
    mutateAsync.mockRejectedValueOnce(new ApiError("denied", 500, { detail: { error: "Database is down" } }));
    mutateAsync.mockRejectedValueOnce(new Error(""));
    const onOk = vi.fn();
    const user = userEvent.setup();
    renderModal(STORED_SETTINGS, { onOk });
    fireEvent.change(screen.getByLabelText("Connection ID"), { target: { value: "conn-42" } });

    await user.click(screen.getByRole("button", { name: "Update" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("denied");
    expect(screen.getByLabelText("Connection ID")).toHaveValue("conn-42");

    await user.click(screen.getByRole("button", { name: "Update" }));
    expect(await screen.findByText("Failed to update CloudZero integration")).toBeInTheDocument();
    expect(onOk).not.toHaveBeenCalled();
  });

  it("puts a validation error from the server on its field and focuses it", async () => {
    const detail = [{ loc: ["body", "timezone"], msg: "Unknown timezone" }];
    mutateAsync.mockRejectedValueOnce(new ApiError("invalid", 422, { detail }));
    const user = userEvent.setup();
    renderModal();
    fireEvent.change(screen.getByLabelText("Connection ID"), { target: { value: "conn-42" } });

    await user.click(screen.getByRole("button", { name: "Update" }));

    expect(await screen.findByText("Unknown timezone")).toBeInTheDocument();
    expect(screen.getByLabelText("Timezone")).toHaveFocus();
  });

  it("discards the edits on Cancel", async () => {
    const onCancel = vi.fn();
    const user = userEvent.setup();
    renderModal(STORED_SETTINGS, { onCancel });
    fireEvent.change(screen.getByLabelText("Connection ID"), { target: { value: "conn-42" } });

    await user.click(screen.getByRole("button", { name: "Cancel" }));

    expect(onCancel).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText("Connection ID")).toHaveValue("stored-connection-id");
  });
});
