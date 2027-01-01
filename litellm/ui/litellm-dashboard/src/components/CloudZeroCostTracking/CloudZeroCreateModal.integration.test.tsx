import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ApiError } from "@/lib/http/client";
import type { components } from "@/lib/http/schema";
import { beforeEach, describe, expect, it, vi } from "vitest";

import CloudZeroCreateModal from "./CloudZeroCreateModal";

const mutateAsync = vi.fn();

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  __esModule: true,
  default: () => ({ accessToken: "test-token" }),
}));

vi.mock("@/app/(dashboard)/hooks/cloudzero/useCloudZeroCreate", () => ({
  useCloudZeroCreate: () => ({ mutateAsync }),
}));

const renderModal = ({ onOk = vi.fn(), onCancel = vi.fn() } = {}) => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <CloudZeroCreateModal open={true} onOk={onOk} onCancel={onCancel} />
    </QueryClientProvider>,
  );
};

const submittedPayload = (): components["schemas"]["CloudZeroInitRequest"] => {
  expect(mutateAsync).toHaveBeenCalledTimes(1);
  return mutateAsync.mock.calls[0][0] as components["schemas"]["CloudZeroInitRequest"];
};

describe("CloudZeroCreateModal submit payload", () => {
  beforeEach(() => {
    mutateAsync.mockReset();
    mutateAsync.mockResolvedValue({ status: "success", message: "saved" });
  });

  it("sends every filled field verbatim", async () => {
    const user = userEvent.setup();
    renderModal();

    fireEvent.change(screen.getByLabelText("CloudZero API Key"), { target: { value: "cz-secret-key" } });
    fireEvent.change(screen.getByLabelText("Connection ID"), { target: { value: "conn-42" } });
    fireEvent.change(screen.getByLabelText("Timezone"), { target: { value: "America/New_York" } });
    await user.click(screen.getByRole("button", { name: "Create" }));

    await vi.waitFor(() =>
      expect(submittedPayload()).toEqual({
        connection_id: "conn-42",
        timezone: "America/New_York",
        api_key: "cz-secret-key",
      }),
    );
  });

  it("defaults an untouched timezone to UTC", async () => {
    const user = userEvent.setup();
    renderModal();

    fireEvent.change(screen.getByLabelText("CloudZero API Key"), { target: { value: "cz-secret-key" } });
    fireEvent.change(screen.getByLabelText("Connection ID"), { target: { value: "conn-42" } });
    await user.click(screen.getByRole("button", { name: "Create" }));

    await vi.waitFor(() =>
      expect(submittedPayload()).toEqual({
        connection_id: "conn-42",
        timezone: "UTC",
        api_key: "cz-secret-key",
      }),
    );
  });

  it("blocks submission and shows both required messages when the form is empty", async () => {
    const user = userEvent.setup();
    renderModal();

    await user.click(screen.getByRole("button", { name: "Create" }));

    expect(await screen.findByText("Enter your CloudZero API key")).toBeInTheDocument();
    expect(screen.getByText("Enter your CloudZero connection ID")).toBeInTheDocument();
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("sends one request and blocks the submit button, Cancel, and Escape until it settles", async () => {
    const { promise, resolve } = Promise.withResolvers<void>();
    mutateAsync.mockReturnValue(promise);
    const onOk = vi.fn();
    const onCancel = vi.fn();
    const user = userEvent.setup();
    renderModal({ onOk, onCancel });
    fireEvent.change(screen.getByLabelText("CloudZero API Key"), { target: { value: "cz-secret-key" } });
    fireEvent.change(screen.getByLabelText("Connection ID"), { target: { value: "conn-42" } });

    await user.type(screen.getByLabelText("Connection ID"), "{Enter}");
    expect(await screen.findByRole("button", { name: "Creating..." })).toBeDisabled();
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
    renderModal({ onOk });
    fireEvent.change(screen.getByLabelText("CloudZero API Key"), { target: { value: "cz-secret-key" } });
    fireEvent.change(screen.getByLabelText("Connection ID"), { target: { value: "conn-42" } });

    await user.click(screen.getByRole("button", { name: "Create" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("denied");
    expect(screen.getByLabelText("Connection ID")).toHaveValue("conn-42");

    await user.click(screen.getByRole("button", { name: "Create" }));
    expect(await screen.findByText("Failed to create CloudZero integration")).toBeInTheDocument();
    expect(onOk).not.toHaveBeenCalled();
  });

  it("puts a validation error from the server on its field and focuses it", async () => {
    const detail = [{ loc: ["body", "timezone"], msg: "Unknown timezone" }];
    mutateAsync.mockRejectedValueOnce(new ApiError("invalid", 422, { detail }));
    const user = userEvent.setup();
    renderModal();
    fireEvent.change(screen.getByLabelText("CloudZero API Key"), { target: { value: "cz-secret-key" } });
    fireEvent.change(screen.getByLabelText("Connection ID"), { target: { value: "conn-42" } });

    await user.click(screen.getByRole("button", { name: "Create" }));

    expect(await screen.findByText("Unknown timezone")).toBeInTheDocument();
    expect(screen.getByLabelText("Timezone")).toHaveFocus();
  });

  it("discards the edits on Cancel", async () => {
    const onCancel = vi.fn();
    const user = userEvent.setup();
    renderModal({ onCancel });
    fireEvent.change(screen.getByLabelText("CloudZero API Key"), { target: { value: "cz-secret-key" } });
    fireEvent.change(screen.getByLabelText("Connection ID"), { target: { value: "conn-42" } });

    await user.click(screen.getByRole("button", { name: "Cancel" }));

    expect(onCancel).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText("Connection ID")).toHaveValue("");
  });

  it.each(["Cancel", "Close", "Create"])("does not show a new error while %s is being pressed", async (name) => {
    const user = userEvent.setup();
    renderModal();
    await user.click(screen.getByLabelText("CloudZero API Key"));

    await user.pointer({ keys: "[MouseLeft>]", target: screen.getByRole("button", { name }) });

    expect(screen.getByLabelText("CloudZero API Key")).toHaveFocus();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
