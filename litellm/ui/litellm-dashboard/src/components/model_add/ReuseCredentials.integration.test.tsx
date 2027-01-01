import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { fireEvent, renderWithProviders, screen, waitFor } from "@/../tests/test-utils";
import { ApiError } from "@/lib/http/client";
import type { components } from "@/lib/http/schema";

import ReuseCredentialsModal, { type ReuseCredentialsSubmitValues } from "./ReuseCredentials";

type CredentialItem = components["schemas"]["CredentialItem"];

const EXISTING_CREDENTIAL: CredentialItem = {
  credential_name: "openai-prod",
  credential_values: { api_key: "stored-credential-value", api_base: "https://api.example.com" },
  credential_info: { custom_llm_provider: "openai" },
};

const renderModal = (
  existingCredential: CredentialItem | null = EXISTING_CREDENTIAL,
  onAddCredential = vi.fn<(values: ReuseCredentialsSubmitValues) => void | Promise<void>>(),
) => {
  const onCancel = vi.fn();
  const setIsCredentialModalOpen = vi.fn();
  renderWithProviders(
    <ReuseCredentialsModal
      isVisible
      onCancel={onCancel}
      onAddCredential={onAddCredential}
      existingCredential={existingCredential}
      setIsCredentialModalOpen={setIsCredentialModalOpen}
    />,
  );
  return { onAddCredential, onCancel, setIsCredentialModalOpen };
};

const submit = async (user: ReturnType<typeof userEvent.setup>) =>
  await user.click(screen.getByRole("button", { name: "Reuse Credentials" }));

describe("ReuseCredentialsModal", () => {
  it("submits the typed name alongside every stored credential value", async () => {
    const user = userEvent.setup();
    const { onAddCredential, setIsCredentialModalOpen } = renderModal();

    const nameInput = screen.getByLabelText("Credential Name:");
    await user.clear(nameInput);
    fireEvent.change(nameInput, { target: { value: "reused-openai" } });
    await submit(user);

    await waitFor(() => expect(onAddCredential).toHaveBeenCalledTimes(1));
    expect(onAddCredential).toHaveBeenCalledWith({
      credential_name: "reused-openai",
      api_key: "stored-credential-value",
      api_base: "https://api.example.com",
    });
    expect(setIsCredentialModalOpen).toHaveBeenCalledWith(false);
  });

  it("seeds the name from the existing credential and submits it untouched", async () => {
    const user = userEvent.setup();
    const { onAddCredential } = renderModal();

    expect(screen.getByLabelText("Credential Name:")).toHaveValue("openai-prod");
    await submit(user);

    await waitFor(() =>
      expect(onAddCredential).toHaveBeenCalledWith({
        credential_name: "openai-prod",
        api_key: "stored-credential-value",
        api_base: "https://api.example.com",
      }),
    );
  });

  it("renders the stored values as read-only inputs", () => {
    renderModal();

    expect(screen.getByLabelText("api_key")).toBeDisabled();
    expect(screen.getByLabelText("api_key")).toHaveValue("stored-credential-value");
    expect(screen.getByLabelText("api_base")).toBeDisabled();
  });

  it("marks credential name required, validates on blur, and clears on change", async () => {
    const user = userEvent.setup();
    renderModal({ credential_name: "", credential_values: {}, credential_info: {} });

    const nameInput = screen.getByLabelText("Credential Name:");
    expect(nameInput).toHaveAttribute("aria-required", "true");
    expect(screen.queryByText("Credential name is required")).not.toBeInTheDocument();

    await user.click(nameInput);
    await user.tab();
    expect(await screen.findByText("Credential name is required")).toBeInTheDocument();
    expect(nameInput).toHaveAttribute("aria-invalid", "true");

    fireEvent.change(nameInput, { target: { value: "fresh-cred" } });
    await waitFor(() => {
      expect(screen.queryByText("Credential name is required")).not.toBeInTheDocument();
    });
  });

  it("blocks submit, shows required error, and focuses input when name is cleared or whitespace", async () => {
    const user = userEvent.setup();
    const { onAddCredential } = renderModal();

    const nameInput = screen.getByLabelText("Credential Name:");
    await user.clear(nameInput);
    await submit(user);

    expect(await screen.findByText("Credential name is required")).toBeInTheDocument();
    expect(nameInput).toHaveFocus();
    expect(onAddCredential).not.toHaveBeenCalled();

    fireEvent.change(nameInput, { target: { value: "   " } });
    await submit(user);
    expect(await screen.findByText("Credential name is required")).toBeInTheDocument();
    expect(onAddCredential).not.toHaveBeenCalled();
  });

  it("shows server errors inline and keeps modal open with input intact on rejection", async () => {
    const user = userEvent.setup();
    const onAddCredential = vi
      .fn()
      .mockRejectedValueOnce(new ApiError("Credential already exists", 400, { detail: "Credential already exists" }));
    const { setIsCredentialModalOpen } = renderModal(EXISTING_CREDENTIAL, onAddCredential);

    await submit(user);

    expect(await screen.findByText("Credential already exists")).toBeInTheDocument();
    expect(setIsCredentialModalOpen).not.toHaveBeenCalled();
    expect(screen.getByLabelText("Credential Name:")).toHaveValue("openai-prod");
  });

  it("maps 422 credential_name server errors directly onto the input", async () => {
    const user = userEvent.setup();
    const onAddCredential = vi.fn().mockRejectedValueOnce(
      new ApiError("Validation error", 422, {
        detail: [{ loc: ["body", "credential_name"], msg: "Name contains invalid characters" }],
      }),
    );
    renderModal(EXISTING_CREDENTIAL, onAddCredential);

    await submit(user);

    expect(await screen.findByText("Name contains invalid characters")).toBeInTheDocument();
    expect(screen.getByLabelText("Credential Name:")).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByLabelText("Credential Name:")).toHaveFocus();
  });

  it("locks submit, disables cancel, and hides close button while request is in flight", async () => {
    const user = userEvent.setup();
    let resolveSave!: () => void;
    const onAddCredential = vi.fn(
      () =>
        new Promise<void>((resolve) => {
          resolveSave = resolve;
        }),
    );
    const { setIsCredentialModalOpen } = renderModal(EXISTING_CREDENTIAL, onAddCredential);

    const submitButton = screen.getByRole("button", { name: "Reuse Credentials" });
    await user.click(submitButton);

    await waitFor(() => expect(submitButton).toBeDisabled());
    expect(submitButton).toHaveAttribute("aria-busy", "true");
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: /close/i })).not.toBeInTheDocument();

    await user.click(submitButton);
    expect(onAddCredential).toHaveBeenCalledTimes(1);

    resolveSave();
    await waitFor(() => expect(setIsCredentialModalOpen).toHaveBeenCalledWith(false));
  });

  it("submits only the name when the credential carries no stored values", async () => {
    const user = userEvent.setup();
    const { onAddCredential } = renderModal({
      credential_name: "bare",
      credential_values: {},
      credential_info: {},
    });

    await submit(user);

    await waitFor(() => expect(onAddCredential).toHaveBeenCalledWith({ credential_name: "bare" }));
  });

  it("closes without submitting when Cancel is clicked", async () => {
    const user = userEvent.setup();
    const { onAddCredential, onCancel } = renderModal();

    await user.click(screen.getByRole("button", { name: "Cancel" }));

    expect(onCancel).toHaveBeenCalledTimes(1);
    expect(onAddCredential).not.toHaveBeenCalled();
  });

  it("preserves a user-typed name when existingCredential finishes loading", async () => {
    const onCancel = vi.fn();
    const onAddCredential = vi.fn();
    const setIsCredentialModalOpen = vi.fn();
    const { rerender } = renderWithProviders(
      <ReuseCredentialsModal
        isVisible
        onCancel={onCancel}
        onAddCredential={onAddCredential}
        existingCredential={null}
        setIsCredentialModalOpen={setIsCredentialModalOpen}
      />,
    );

    const nameInput = screen.getByLabelText("Credential Name:");
    fireEvent.change(nameInput, { target: { value: "my-custom-name" } });

    rerender(
      <ReuseCredentialsModal
        isVisible
        onCancel={onCancel}
        onAddCredential={onAddCredential}
        existingCredential={EXISTING_CREDENTIAL}
        setIsCredentialModalOpen={setIsCredentialModalOpen}
      />,
    );

    expect(screen.getByLabelText("Credential Name:")).toHaveValue("my-custom-name");
  });

  it("submits on Enter from the name field", async () => {
    const user = userEvent.setup();
    const { onAddCredential } = renderModal();

    await user.type(screen.getByLabelText("Credential Name:"), "{Enter}");

    await waitFor(() => expect(onAddCredential).toHaveBeenCalledTimes(1));
  });
});
