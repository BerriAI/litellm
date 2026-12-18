import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, act, fireEvent } from "@testing-library/react";
import OAuthFormFields from "./OAuthFormFields";
import { McpFormHarness as WithForm } from "./McpFormTestHarness";
import { useControlPlane } from "@/contexts/ControlPlaneContext";

vi.mock("@/contexts/ControlPlaneContext", () => ({ useControlPlane: vi.fn(() => null) }));

// ── tests ─────────────────────────────────────────────────────────────────────

describe("OAuthFormFields", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  // ── visibility by flow type ─────────────────────────────────────────────────

  // The RFC 8707 resource indicator applies to both OAuth arms: the interactive authorize/token legs
  // and the M2M client_credentials fetch. It must render in each, or the arm missing it can only be
  // configured through the API.
  describe("resource indicator field", () => {
    it("renders in interactive mode", () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );
      expect(screen.getByText("Resource Indicator (optional)")).toBeInTheDocument();
    });

    it("renders in M2M mode", () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={true} />
        </WithForm>,
      );
      expect(screen.getByText("Resource Indicator (optional)")).toBeInTheDocument();
    });

    it("keeps one placeholder when editing, since the stored value is returned and shown", () => {
      // Non-secret admin config is no longer redacted out of responses, so the field mounts with its
      // real value and an emptied field clears it. There is no keep-existing state left to signal.
      render(
        <WithForm>
          <OAuthFormFields isM2M={false} isEditing={true} />
        </WithForm>,
      );
      expect(screen.getByPlaceholderText("auto, or https://mcp.example.com/mcp")).toBeInTheDocument();
    });

    it("submits its value under credentials.upstream_resource", async () => {
      const onFinish = vi.fn();
      render(
        <WithForm onFinish={onFinish}>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );
      const input = screen.getByPlaceholderText("auto, or https://mcp.example.com/mcp");
      await act(async () => {
        fireEvent.change(input, { target: { value: "api://finance-api/.default" } });
      });
      await act(async () => {
        fireEvent.click(screen.getByText("Submit"));
      });
      await waitFor(() => {
        expect(onFinish).toHaveBeenCalledWith(
          expect.objectContaining({
            credentials: expect.objectContaining({ upstream_resource: "api://finance-api/.default" }),
          }),
        );
      });
    });
  });

  describe("interactive mode (isM2M=false)", () => {
    it("keeps OAuth authorization visible but disabled in control-plane mode", () => {
      vi.mocked(useControlPlane).mockReturnValueOnce({} as NonNullable<ReturnType<typeof useControlPlane>>);
      render(
        <WithForm>
          <OAuthFormFields
            isM2M={false}
            oauthFlow={{ startOAuthFlow: vi.fn(), status: "idle", error: null, tokenResponse: null }}
          />
        </WithForm>,
      );

      expect(screen.getByRole("button", { name: "Authorize & Fetch Token" })).toBeDisabled();
    });

    it("renders Token Validation Rules field", () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );
      expect(screen.getByText("Token Validation Rules (optional)")).toBeInTheDocument();
    });

    it("renders Token Storage TTL field", () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );
      expect(screen.getByText("Token Storage TTL (seconds, optional)")).toBeInTheDocument();
    });

    it("renders standard interactive fields alongside the new fields", () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );
      expect(screen.getByText("Authorization URL (optional)")).toBeInTheDocument();
      expect(screen.getByText("Registration URL (optional)")).toBeInTheDocument();
      expect(screen.getByText("Token Validation Rules (optional)")).toBeInTheDocument();
      expect(screen.getByText("Token Storage TTL (seconds, optional)")).toBeInTheDocument();
    });
  });

  describe("identity binding signing keys field", () => {
    it("is offered only for a saved server that has an identity binding", () => {
      const { unmount } = render(
        <WithForm>
          <OAuthFormFields isM2M={false} isEditing />
        </WithForm>,
      );
      expect(screen.queryByText("Identity Binding Signing Keys (JWKS, optional)")).not.toBeInTheDocument();
      unmount();

      render(
        <WithForm>
          <OAuthFormFields isM2M={false} isEditing hasIdentityBinding />
        </WithForm>,
      );
      expect(screen.getByText("Identity Binding Signing Keys (JWKS, optional)")).toBeInTheDocument();
    });

    it("submits the pasted JWK Set under oauth_identity_binding_jwks_json and refuses text that is not JSON", async () => {
      const onFinish = vi.fn();
      render(
        <WithForm onFinish={onFinish}>
          <OAuthFormFields isM2M={false} isEditing hasIdentityBinding />
        </WithForm>,
      );
      const textarea = screen.getByRole("textbox", { name: /Identity Binding Signing Keys/ });

      fireEvent.change(textarea, { target: { value: "{not json" } });
      expect(await screen.findByText("Must be valid JSON")).toBeInTheDocument();

      fireEvent.change(textarea, { target: { value: '{"keys":[{"kid":"key-1"}]}' } });
      fireEvent.click(screen.getByText("Submit"));
      await waitFor(() => {
        expect(onFinish).toHaveBeenCalledWith(
          expect.objectContaining({ oauth_identity_binding_jwks_json: '{"keys":[{"kid":"key-1"}]}' }),
        );
      });
    });
  });

  describe("M2M mode (isM2M=true)", () => {
    it("does NOT render Token Validation Rules field", () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={true} />
        </WithForm>,
      );
      expect(screen.queryByText("Token Validation Rules (optional)")).not.toBeInTheDocument();
    });

    it("does NOT render Token Storage TTL field", () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={true} />
        </WithForm>,
      );
      expect(screen.queryByText("Token Storage TTL (seconds, optional)")).not.toBeInTheDocument();
    });

    it("still renders M2M-specific fields", () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={true} />
        </WithForm>,
      );
      expect(screen.getByText("Client ID")).toBeInTheDocument();
      expect(screen.getByText("Token URL")).toBeInTheDocument();
    });
  });

  describe("token endpoint auth method selector", () => {
    it("renders directly below the Token URL field in interactive mode", () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );
      const tokenUrlLabel = screen.getByText("Token URL (optional)");
      const authMethodLabel = screen.getByText("Token Endpoint Auth Method (optional)");
      expect(tokenUrlLabel.compareDocumentPosition(authMethodLabel) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    });

    it("renders directly below the Token URL field in M2M mode", () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={true} />
        </WithForm>,
      );
      const tokenUrlLabel = screen.getByText("Token URL");
      const authMethodLabel = screen.getByText("Token Endpoint Auth Method (optional)");
      expect(tokenUrlLabel.compareDocumentPosition(authMethodLabel) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    });

    it("offers client_secret_basic and client_secret_post options", async () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );
      const selector = screen.getByLabelText("Token Endpoint Auth Method (optional)");
      await act(async () => {
        fireEvent.mouseDown(selector);
      });
      await waitFor(() => {
        expect(screen.getByText("Client Secret Basic")).toBeInTheDocument();
        expect(screen.getByText("Client Secret Post")).toBeInTheDocument();
      });
    });
  });

  // ── token_validation_json inline JSON validator ──────────────────────────────

  describe("token_validation_json validation", () => {
    it("accepts empty value without error", async () => {
      const onFinish = vi.fn();
      render(
        <WithForm onFinish={onFinish}>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );

      // Leave the textarea empty and submit
      const submitBtn = screen.getByRole("button", { name: "Submit" });
      await act(async () => {
        fireEvent.click(submitBtn);
      });

      await waitFor(() => {
        expect(screen.queryByText("Must be valid JSON")).not.toBeInTheDocument();
      });
    });

    it("accepts a valid JSON object without error", async () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );

      const textarea = document.getElementById("token_validation_json") as HTMLTextAreaElement;
      await act(async () => {
        fireEvent.change(textarea, { target: { value: '{"organization": "my-org"}' } });
      });

      const submitBtn = screen.getByRole("button", { name: "Submit" });
      await act(async () => {
        fireEvent.click(submitBtn);
      });

      await waitFor(() => {
        expect(screen.queryByText("Must be valid JSON")).not.toBeInTheDocument();
      });
    });

    it("shows 'Must be valid JSON' error for malformed JSON", async () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );

      const textarea = document.getElementById("token_validation_json") as HTMLTextAreaElement;
      await act(async () => {
        fireEvent.change(textarea, { target: { value: "not-valid-json{" } });
      });

      const submitBtn = screen.getByRole("button", { name: "Submit" });
      await act(async () => {
        fireEvent.click(submitBtn);
      });

      await waitFor(() => {
        expect(screen.getByText("Must be valid JSON")).toBeInTheDocument();
      });
    });

    it("shows error for a plain string value (not a JSON object)", async () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );

      const textarea = document.getElementById("token_validation_json") as HTMLTextAreaElement;
      await act(async () => {
        // A bare string is valid JSON but we still want to accept it; only truly
        // unparseable text should fail.  Bare "hello" is actually invalid JSON
        // (no quotes), so it should fail.
        fireEvent.change(textarea, { target: { value: "hello" } });
      });

      const submitBtn = screen.getByRole("button", { name: "Submit" });
      await act(async () => {
        fireEvent.click(submitBtn);
      });

      await waitFor(() => {
        expect(screen.getByText("Must be valid JSON")).toBeInTheDocument();
      });
    });

    it("whitespace-only value is treated as empty and passes validation", async () => {
      const onFinish = vi.fn();
      render(
        <WithForm onFinish={onFinish}>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );

      const textarea = document.getElementById("token_validation_json") as HTMLTextAreaElement;
      await act(async () => {
        fireEvent.change(textarea, { target: { value: "   " } });
      });

      const submitBtn = screen.getByRole("button", { name: "Submit" });
      await act(async () => {
        fireEvent.click(submitBtn);
      });

      await waitFor(() => {
        expect(screen.queryByText("Must be valid JSON")).not.toBeInTheDocument();
      });
    });
  });

  describe("token header field", () => {
    it("renders on the M2M flow", () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={true} />
        </WithForm>,
      );
      expect(screen.getByPlaceholderText("Authorization")).toBeInTheDocument();
    });

    it("renders on the interactive flow", () => {
      render(
        <WithForm>
          <OAuthFormFields isM2M={false} />
        </WithForm>,
      );
      expect(screen.getByPlaceholderText("Authorization")).toBeInTheDocument();
    });

    it("submits its value under credentials.upstream_token_header", async () => {
      const onFinish = vi.fn();
      render(
        <WithForm onFinish={onFinish}>
          <OAuthFormFields isM2M={true} />
        </WithForm>,
      );
      fireEvent.change(screen.getByPlaceholderText("Authorization"), { target: { value: "esb-oauth" } });
      fireEvent.click(screen.getByText("Submit"));
      await waitFor(() => {
        expect(onFinish).toHaveBeenCalledWith(
          expect.objectContaining({
            credentials: expect.objectContaining({ upstream_token_header: "esb-oauth" }),
          }),
        );
      });
    });
  });
});
