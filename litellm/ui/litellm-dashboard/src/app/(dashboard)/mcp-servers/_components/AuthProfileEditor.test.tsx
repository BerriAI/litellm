import React from "react";
import { describe, it, expect, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import AuthProfileEditor, { type AuthProfileEditorProps, type AuthProfileView } from "./AuthProfileEditor";

const TOKEN_URL = "https://auth.example.com/token";
const bearer: AuthProfileView = { id: "build", auth_type: "bearer_token" };
const oauth: AuthProfileView = { id: "deploy", auth_type: "oauth2", token_url: TOKEN_URL, scopes: ["read"] };
const oauthAsSent = {
  id: "deploy",
  auth_type: "oauth2",
  oauth2_flow: "client_credentials",
  token_url: TOKEN_URL,
  scopes: ["read"],
};

const renderEditor = (props: Partial<AuthProfileEditorProps> = {}) => {
  const onChange = vi.fn<AuthProfileEditorProps["onChange"]>();
  render(<AuthProfileEditor accounts={[]} onChange={onChange} {...props} />);
  return { onChange, user: userEvent.setup() };
};

const account = (number: number) => within(screen.getByRole("group", { name: `Account ${number}` }));

describe("AuthProfileEditor", () => {
  it("reports nothing until the admin changes something", () => {
    const { onChange } = renderEditor({ accounts: [bearer, oauth] });

    expect(onChange).not.toHaveBeenCalled();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("adds an account and sends the token the admin typed", async () => {
    const { onChange, user } = renderEditor();
    expect(screen.getByText("No named accounts.")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Add account" }));
    expect(account(1).getAllByRole("alert")).toHaveLength(2);
    expect(onChange).toHaveBeenLastCalledWith([{ id: "", auth_type: "bearer_token" }], false);

    await user.type(account(1).getByLabelText("Account ID"), "build");
    await user.type(account(1).getByLabelText("Token"), "stub-token");

    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(onChange).toHaveBeenLastCalledWith(
      [{ id: "build", auth_type: "bearer_token", authentication_token: "stub-token" }],
      true,
    );
  });

  it("adds an OAuth account with its client, token URL and scopes", async () => {
    const { onChange, user } = renderEditor();

    await user.click(screen.getByRole("button", { name: "Add account" }));
    await user.type(account(1).getByLabelText("Account ID"), "deploy");
    await user.click(account(1).getByRole("combobox", { name: "Auth type" }));
    await user.click(await screen.findByRole("option", { name: "OAuth" }));
    await user.type(account(1).getByLabelText("Token URL"), TOKEN_URL);
    await user.type(account(1).getByLabelText("Scopes (space separated)"), "read  write");
    await user.type(account(1).getByLabelText("Client ID"), "stub-client");
    expect(onChange.mock.lastCall?.[1]).toBe(false);
    await user.type(account(1).getByLabelText("Client secret"), "stub-secret");

    expect(onChange).toHaveBeenLastCalledWith(
      [
        {
          ...oauthAsSent,
          scopes: ["read", "write"],
          client_id: "stub-client",
          client_secret: "stub-secret",
          token_endpoint_auth_method: null,
        },
      ],
      true,
    );
  });

  it("inherits nothing when an account is removed and its ID added again", async () => {
    const stored: AuthProfileView = { ...oauth, token_endpoint_auth_method: "client_secret_basic" };
    const { onChange, user } = renderEditor({ accounts: [stored] });

    await user.click(screen.getByRole("button", { name: "Remove account 1" }));
    await user.click(screen.getByRole("button", { name: "Add account" }));
    await user.type(account(1).getByLabelText("Account ID"), "deploy");
    await user.click(account(1).getByRole("combobox", { name: "Auth type" }));
    await user.click(await screen.findByRole("option", { name: "OAuth" }));
    await user.type(account(1).getByLabelText("Token URL"), TOKEN_URL);
    await user.type(account(1).getByLabelText("Client ID"), "stub-client");
    await user.type(account(1).getByLabelText("Client secret"), "stub-secret");

    expect(onChange.mock.lastCall?.[0]).toStrictEqual([
      {
        ...oauthAsSent,
        scopes: null,
        client_id: "stub-client",
        client_secret: "stub-secret",
        token_endpoint_auth_method: null,
      },
    ]);
  });

  it("sends the way the admin chose for the client secret, and null to drop a stored one", async () => {
    const stored: AuthProfileView = { ...oauth, token_endpoint_auth_method: "client_secret_post" };
    const { onChange, user } = renderEditor({ accounts: [stored] });
    const method = () => account(1).getByRole("combobox", { name: "Token Endpoint Auth Method (optional)" });
    expect(method()).toHaveTextContent("Client Secret Post");

    await user.click(method());
    await user.click(await screen.findByRole("option", { name: "Client Secret Basic" }));
    expect(onChange).toHaveBeenLastCalledWith(
      [{ ...oauthAsSent, token_endpoint_auth_method: "client_secret_basic" }],
      true,
    );

    await user.click(method());
    await user.click(await screen.findByRole("option", { name: "Default (Client Secret Post)" }));
    expect(onChange).toHaveBeenLastCalledWith([{ ...oauthAsSent, token_endpoint_auth_method: null }], true);
  });

  it("shows that the stored accounts can't be read and offers no way to replace them", () => {
    renderEditor({ accounts: "unreadable" });

    expect(screen.getByText("The stored accounts can't be read.")).toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(screen.queryByText("No named accounts.")).not.toBeInTheDocument();
  });

  it("clearing", async () => {
    const plain: AuthProfileView = { ...oauth, id: "plain", scopes: undefined };
    const { onChange, user } = renderEditor({ accounts: [oauth, plain] });

    await user.clear(account(1).getByLabelText("Scopes (space separated)"));

    expect(onChange.mock.lastCall?.[0]).toEqual([
      { ...oauthAsSent, scopes: null },
      { id: "plain", auth_type: "oauth2", oauth2_flow: "client_credentials", token_url: TOKEN_URL },
    ]);
  });

  it("edits", async () => {
    const { onChange, user } = renderEditor({ accounts: [bearer, oauth] });

    expect(account(1).getByLabelText("Account ID")).toBeDisabled();
    expect(account(1).getByLabelText("Token")).toHaveValue("");
    expect(account(1).getByLabelText("Token")).toHaveAttribute("placeholder", "Set. Leave blank to keep it.");
    await user.type(account(2).getByLabelText("Client secret"), "new-secret");
    expect(onChange).toHaveBeenLastCalledWith(
      [
        { id: "build", auth_type: "bearer_token" },
        { ...oauthAsSent, client_secret: "new-secret" },
      ],
      true,
    );

    await user.click(screen.getByRole("button", { name: "Remove account 1" }));
    expect(onChange).toHaveBeenLastCalledWith([{ ...oauthAsSent, client_secret: "new-secret" }], true);
    await user.click(screen.getByRole("button", { name: "Remove account 1" }));
    expect(onChange).toHaveBeenLastCalledWith([], true);
  });

  it("keeps the stored token endpoint auth method when the scopes are edited", async () => {
    const stored: AuthProfileView = { ...oauth, token_endpoint_auth_method: "client_secret_post" };
    const { onChange, user } = renderEditor({ accounts: [stored] });

    await user.type(account(1).getByLabelText("Scopes (space separated)"), " write");

    expect(onChange).toHaveBeenLastCalledWith(
      [{ ...oauthAsSent, scopes: ["read", "write"], token_endpoint_auth_method: "client_secret_post" }],
      true,
    );
    await user.click(account(1).getByRole("combobox", { name: "Auth type" }));
    await user.click(await screen.findByRole("option", { name: "API Key" }));
    expect(onChange.mock.lastCall?.[0]).toStrictEqual([{ id: "deploy", auth_type: "api_key" }]);
  });

  it("asks for both client values again when the token URL changes", async () => {
    const { onChange, user } = renderEditor({ accounts: [oauth] });

    await user.type(account(1).getByLabelText("Token URL"), "2");

    expect(account(1).getAllByText("Type this again: the auth type or token URL changed.")).toHaveLength(2);
    expect(onChange.mock.lastCall?.[1]).toBe(false);
  });

  it("asks for the token again when the auth type changes", async () => {
    const { onChange, user } = renderEditor({ accounts: [bearer] });

    await user.click(account(1).getByRole("combobox", { name: "Auth type" }));
    await user.click(await screen.findByRole("option", { name: "API Key" }));

    expect(account(1).getByLabelText("Token")).toHaveAccessibleDescription(
      "Type this again: the auth type or token URL changed.",
    );
    expect(onChange).toHaveBeenLastCalledWith([{ id: "build", auth_type: "api_key" }], false);
  });

  it("asks for a stored secret the server can't read", async () => {
    const { onChange, user } = renderEditor({ accounts: [bearer], unreadable: ["build"] });

    expect(account(1).getByLabelText("Token")).toHaveAccessibleDescription(
      "The stored value can't be read. Type it again.",
    );
    await user.type(account(1).getByLabelText("Token"), "stub-token");

    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(onChange.mock.lastCall?.[1]).toBe(true);
  });

  it.each([
    ["Default", 'The name "default" is reserved.'],
    ["BUILD", "Another account already uses this ID."],
    ["two words", "Use up to 64 letters, numbers, - or _."],
    ["a".repeat(65), "Use up to 64 letters, numbers, - or _."],
  ])("refuses the account ID %s", async (id, message) => {
    const { onChange, user } = renderEditor({ accounts: [bearer] });

    await user.click(screen.getByRole("button", { name: "Add account" }));
    await user.type(account(2).getByLabelText("Account ID"), id);
    await user.type(account(2).getByLabelText("Token"), "stub-token");

    expect(account(2).getByLabelText("Account ID")).toHaveAccessibleDescription(message);
    expect(onChange.mock.lastCall?.[1]).toBe(false);
  });

  it.each([
    "auth.example.com",
    "ftp://auth.example.com",
    "https:auth.example.com",
    "https://user@auth.example.com",
    "https://auth.example.com/#token",
    "https://auth.example.com:0/token",
    "http:///token",
    "https://@auth.example.com/token",
  ])("refuses the token URL %s", async (url) => {
    const { onChange, user } = renderEditor({ accounts: [oauth] });

    await user.clear(account(1).getByLabelText("Token URL"));
    await user.type(account(1).getByLabelText("Token URL"), url);

    expect(account(1).getByLabelText("Token URL")).toHaveAccessibleDescription("Enter an http or https URL.");
    expect(onChange.mock.lastCall?.[1]).toBe(false);
  });

  it("shows the accounts but changes nothing when read only", () => {
    renderEditor({ accounts: [oauth], readOnly: true, unreadable: ["deploy"] });

    for (const label of ["Account ID", "Token URL", "Scopes (space separated)", "Client ID", "Client secret"]) {
      expect(account(1).getByLabelText(label)).toBeDisabled();
    }
    expect(account(1).getByRole("combobox", { name: "Auth type" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: /Add|Remove/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
