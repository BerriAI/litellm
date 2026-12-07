import React from "react";
import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import PassthroughAuthorizeSection from "./PassthroughAuthorizeSection";
import { McpFormHarness } from "./McpFormTestHarness";

const WithForm = McpFormHarness;

const noopFlow = { startOAuthFlow: () => {}, status: "idle", error: null, tokenResponse: null };

describe("PassthroughAuthorizeSection credential-class-aware copy", () => {
  it("shows keep-existing copy when the credential class is unchanged (true_passthrough <-> oauth_delegate)", () => {
    render(
      <WithForm>
        <PassthroughAuthorizeSection
          authType="oauth_delegate"
          oauthFlow={noopFlow}
          isEditing
          savedAuthType="true_passthrough"
        />
      </WithForm>,
    );
    expect(screen.getByPlaceholderText("Leave blank to keep the currently saved app (if any)")).toBeInTheDocument();
    expect(screen.getByPlaceholderText("Leave blank to keep the currently saved secret (if any)")).toBeInTheDocument();
  });

  it("shows the discard warning copy when switching from a different class (oauth2 -> true_passthrough)", () => {
    render(
      <WithForm>
        <PassthroughAuthorizeSection
          authType="true_passthrough"
          oauthFlow={noopFlow}
          isEditing
          savedAuthType="oauth2"
        />
      </WithForm>,
    );
    expect(screen.getByPlaceholderText("Leave blank to use dynamic client registration")).toBeInTheDocument();
    expect(screen.getByPlaceholderText("Leave blank for public clients / PKCE")).toBeInTheDocument();
    expect(screen.getByText(/Switching the auth type discards the previously saved app/)).toBeInTheDocument();
  });

  it("shows the keep+warn banner when the upstream may no longer match", () => {
    render(
      <WithForm>
        <PassthroughAuthorizeSection authType="true_passthrough" oauthFlow={noopFlow} appMayNotMatchUpstream />
      </WithForm>,
    );
    expect(screen.getByText(/registered for the previous upstream/)).toBeInTheDocument();
  });
});

describe("PassthroughAuthorizeSection caller token checks", () => {
  const CHECK_LABELS = ["Accepted audiences", "Accepted scopes (any of)", "Required scopes (all of)", "Scopes claim"];

  it.each(["true_passthrough", "oauth_delegate"])("shows the caller token check fields for %s", (authType) => {
    render(
      <WithForm>
        <PassthroughAuthorizeSection authType={authType} oauthFlow={noopFlow} />
      </WithForm>,
    );
    for (const label of CHECK_LABELS) {
      expect(screen.getByLabelText(label)).toBeInTheDocument();
    }
  });

  it("hides the caller token check fields for other auth types", () => {
    render(
      <WithForm>
        <PassthroughAuthorizeSection authType="oauth2" oauthFlow={noopFlow} />
      </WithForm>,
    );
    expect(screen.queryByLabelText("Accepted audiences")).not.toBeInTheDocument();
  });

  const submitTyped = async (defaultValues: Record<string, unknown>, typed: string) => {
    const onFinish = vi.fn();
    render(
      <McpFormHarness defaultValues={defaultValues} onFinish={onFinish}>
        <PassthroughAuthorizeSection authType="oauth_delegate" oauthFlow={noopFlow} />
      </McpFormHarness>,
    );
    await userEvent.type(screen.getByLabelText("Accepted scopes (any of)"), typed);
    await userEvent.click(await screen.findByText(`Create "${typed}"`));
    await userEvent.click(screen.getByRole("button", { name: "Submit" }));
    return onFinish.mock.calls[0][0].accepted_scopes;
  };

  it("keeps a typed claim value containing a comma as one entry", async () => {
    expect(await submitTyped({}, "a,b")).toEqual(["a,b"]);
  });

  it("keeps claim values that differ only in case", async () => {
    expect(await submitTyped({ accepted_scopes: ["Read"] }, "read")).toEqual(["Read", "read"]);
  });

  it("adds a typed audience on Enter instead of submitting the form", async () => {
    const onFinish = vi.fn();
    render(
      <McpFormHarness onFinish={onFinish}>
        <PassthroughAuthorizeSection authType="true_passthrough" oauthFlow={noopFlow} />
      </McpFormHarness>,
    );
    await userEvent.type(screen.getByLabelText("Accepted audiences"), "api://billing-mcp{Enter}");

    expect(onFinish).not.toHaveBeenCalled();
    await userEvent.click(screen.getByRole("button", { name: "Submit" }));
    expect(onFinish.mock.calls[0][0].accepted_audiences).toEqual(["api://billing-mcp"]);
  });

  it.each([
    [["mcp:read:all"], "mcp:read", ["mcp:read:all", "mcp:read"]],
    [["mcp:read"], "mcp:read", ["mcp:read"]],
    [["Read"], "read", ["Read", "read"]],
    [["mcp:read"], "admin", ["mcp:read", "admin"]],
    [["mcp:read"], "mcp:read:all{ArrowDown}{ArrowDown}", ["mcp:read", "mcp:read:all"]],
  ])("with %j saved, Enter on %j keeps %j", async (saved, typed, expected) => {
    const onFinish = vi.fn();
    render(
      <McpFormHarness defaultValues={{ accepted_scopes: saved }} onFinish={onFinish}>
        <PassthroughAuthorizeSection authType="oauth_delegate" oauthFlow={noopFlow} />
      </McpFormHarness>,
    );
    await userEvent.type(screen.getByLabelText("Accepted scopes (any of)"), `${typed}{Enter}`);

    expect(onFinish).not.toHaveBeenCalled();
    await userEvent.click(screen.getByRole("button", { name: "Submit" }));
    expect(onFinish.mock.calls[0][0].accepted_scopes).toEqual(expected);
  });

  it.each([["{Enter}"], ["   {Enter}"]])(
    "keeps every saved entry when %j is pressed with no typed value",
    async (keys) => {
      const saved = ["mcp:admin", "mcp:read"];
      const onFinish = vi.fn();
      render(
        <McpFormHarness defaultValues={{ required_scopes: saved }} onFinish={onFinish}>
          <PassthroughAuthorizeSection authType="oauth_delegate" oauthFlow={noopFlow} />
        </McpFormHarness>,
      );
      const input = screen.getByLabelText("Required scopes (all of)");
      await userEvent.click(input);
      await userEvent.type(input, keys);

      expect(onFinish).not.toHaveBeenCalled();
      expect(screen.getByLabelText("mcp:read")).toBeInTheDocument();
      await userEvent.click(screen.getByRole("button", { name: "Submit" }));
      expect(onFinish.mock.calls[0][0].required_scopes).toEqual(saved);
    },
  );
});
