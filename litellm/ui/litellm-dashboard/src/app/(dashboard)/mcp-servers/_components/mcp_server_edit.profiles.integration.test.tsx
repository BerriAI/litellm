import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import * as networking from "@/components/networking";
import type { MCPServer } from "@/components/mcp_tools/types";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import MCPServerEdit from "./mcp_server_edit";
import { selectOption } from "./testUtils";

vi.mock("@/components/networking", () => ({
  updateMCPServer: vi.fn(),
  listMCPTools: vi.fn().mockResolvedValue({ tools: [], error: null }),
  storeMCPOAuthUserCredential: vi.fn().mockResolvedValue({}),
  testMCPToolsListRequest: vi.fn().mockResolvedValue({ tools: [], error: null }),
}));

const oauthFlow = vi.hoisted(() => ({ onBeforeRedirect: null as (() => void) | null }));

vi.mock("@/hooks/useMcpOAuthFlow", () => ({
  useMcpOAuthFlow: (options?: { onBeforeRedirect?: () => void }) => {
    oauthFlow.onBeforeRedirect = options?.onBeforeRedirect ?? null;
    return { startOAuthFlow: vi.fn(), status: "idle", error: null, tokenResponse: null, reset: vi.fn() };
  },
}));

vi.mock("./mcp_server_cost_config", () => ({
  default: () => <div data-testid="mcp-cost-config" />,
}));

const TOKEN_URL = "https://auth.example.com/token";

const BASE: MCPServer = {
  server_id: "srv_1",
  server_name: "srv",
  alias: "srv_alias",
  description: "a server",
  transport: "http",
  url: "https://example.com/mcp",
  auth_type: "none",
  created_at: "2024-01-01T00:00:00Z",
  created_by: "user-1",
  updated_at: "2024-01-01T00:00:00Z",
  updated_by: "user-1",
  mcp_access_groups: [],
};

const WITH_PROFILE: MCPServer = {
  ...BASE,
  additional_auth: [
    { id: "tickets-bots", auth_type: "oauth2", oauth2_flow: "client_credentials", token_url: TOKEN_URL },
  ],
};

const renderEdit = (server: MCPServer) =>
  render(
    <MCPServerEdit
      mcpServer={server}
      accessToken="access-token"
      userID="user-1"
      onCancel={vi.fn()}
      onSuccess={vi.fn()}
      availableAccessGroups={[]}
    />,
  );

const save = async () => {
  await act(async () => {
    screen.getAllByRole("button", { name: "Save Changes" })[0].click();
  });
};

const savedPayload = async (): Promise<Record<string, unknown>> => {
  await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalled());
  return vi.mocked(networking.updateMCPServer).mock.calls[0][1] as Record<string, unknown>;
};

const change = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });

const fillNewOauthProfile = () => {
  change("Profile ID", "wiki-bots");
  change("Client ID", "bot-app");
  change("Client secret", "s3cret");
  change("Token URL", TOKEN_URL);
};

describe("MCP server edit auth profiles", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(networking.updateMCPServer).mockResolvedValue(WITH_PROFILE as never);
  });

  it("shows the stored profiles with their ids fixed and no secret", () => {
    renderEdit(WITH_PROFILE);

    expect(screen.getByLabelText("Profile ID")).toHaveValue("tickets-bots");
    expect(screen.getByLabelText("Profile ID")).toBeDisabled();
    expect(screen.getByLabelText("Token URL")).toHaveValue(TOKEN_URL);
    expect(screen.getByLabelText("Client secret")).toHaveValue("");
  });

  describe("on a server whose default credential is a bearer token", () => {
    const BEARER: MCPServer = { ...WITH_PROFILE, auth_type: "bearer_token" };
    const defaultSecret = () => screen.getByPlaceholderText(/Enter token or secret/);

    it("lists the default credential first, with no remove control", () => {
      renderEdit(BEARER);

      expect(screen.getByText("default")).toBeInTheDocument();
      expect(screen.getAllByRole("button", { name: /^Remove auth profile/ })).toHaveLength(1);
      expect(defaultSecret()).toHaveValue("");
    });

    it("saves a retyped default secret at the top level and the named row in additional_auth", async () => {
      renderEdit(BEARER);
      fireEvent.change(defaultSecret(), { target: { value: "rotated-default" } });
      change("Scopes", "tickets.read");
      await save();

      const payload = await savedPayload();
      expect(payload.auth_type).toBe("bearer_token");
      expect(payload.credentials).toEqual({ auth_value: "rotated-default" });
      expect(payload.additional_auth).toEqual([
        {
          id: "tickets-bots",
          auth_type: "oauth2",
          oauth2_flow: "client_credentials",
          token_url: TOKEN_URL,
          scopes: ["tickets.read"],
          token_endpoint_auth_method: null,
        },
      ]);
    });

    it("keeps every stored secret when the admin leaves them blank", async () => {
      renderEdit(BEARER);
      change("Description", "renamed");
      await save();

      const payload = await savedPayload();
      expect(payload.credentials).toBeUndefined();
      expect(Object.keys(payload)).not.toContain("additional_auth");
    });
  });

  it("leaves the stored profiles alone when the admin saves without touching them", async () => {
    renderEdit(WITH_PROFILE);
    await save();

    expect(Object.keys(await savedPayload())).not.toContain("additional_auth");
  });

  it("sends an empty list when the admin removes the only profile", async () => {
    renderEdit(WITH_PROFILE);
    fireEvent.click(screen.getByRole("button", { name: /^Remove auth profile 1/ }));
    await save();

    expect((await savedPayload()).additional_auth).toEqual([]);
  });

  it("leaves the stored profiles alone when an added row is removed again", async () => {
    renderEdit(WITH_PROFILE);
    fireEvent.click(screen.getByRole("button", { name: "Add credential" }));
    fireEvent.click(screen.getByRole("button", { name: "Remove auth profile 2" }));
    await save();

    expect(Object.keys(await savedPayload())).not.toContain("additional_auth");
  });

  it.each([
    ["scopes only", { Scopes: "tickets.read" }, { scopes: ["tickets.read"] }, ["client_id", "client_secret"]],
    ["a retyped client secret", { "Client secret": "rotated" }, { client_secret: "rotated" }, ["client_id"]],
    ["a retyped client id", { "Client ID": "bot-app-2" }, { client_id: "bot-app-2" }, ["client_secret"]],
  ])("edits %s and sends only what was typed", async (_name, edits, sent, absent) => {
    renderEdit(WITH_PROFILE);
    Object.entries(edits).forEach(([label, value]) => change(label, value));
    await save();

    const [profile] = (await savedPayload()).additional_auth as Record<string, unknown>[];
    expect(profile).toMatchObject({ id: "tickets-bots", token_url: TOKEN_URL, ...sent });
    absent.forEach((field) => expect(Object.keys(profile)).not.toContain(field));
  });

  it("blocks a changed token URL until both credentials are typed again", async () => {
    renderEdit(WITH_PROFILE);
    change("Token URL", "https://other.example.com/token");
    await save();

    expect(toast.fromError).toHaveBeenCalledWith('Fix auth profile "tickets-bots" before saving.');
    expect(networking.updateMCPServer).not.toHaveBeenCalled();

    change("Client ID", "bot-app");
    change("Client secret", "s3cret");
    await save();
    const [profile] = (await savedPayload()).additional_auth as Record<string, unknown>[];
    expect(profile).toMatchObject({
      token_url: "https://other.example.com/token",
      client_id: "bot-app",
      client_secret: "s3cret",
    });
  });

  it("asks for a missing profile id instead of quoting an empty one", async () => {
    renderEdit(BASE);
    fireEvent.click(screen.getByRole("button", { name: "Add credential" }));
    change("Client ID", "bot-app");
    change("Client secret", "s3cret");
    change("Token URL", TOKEN_URL);
    await save();

    expect(toast.fromError).toHaveBeenCalledWith("Give every auth profile an ID before saving.");
    expect(networking.updateMCPServer).not.toHaveBeenCalled();
  });

  it.each([
    ["an OpenAPI-backed", { spec_path: "https://example.com/openapi.json" }],
    ["a bring-your-own-key", { is_byok: true }],
    ["a stdio", { transport: "stdio", url: null, command: "npx" }],
  ])("does not offer profiles on %s server", (_name, overrides) => {
    renderEdit({ ...BASE, ...overrides } as MCPServer);

    expect(screen.queryByRole("button", { name: "Add credential" })).not.toBeInTheDocument();
  });

  it("drops unsaved profile rows when the transport changes to OpenAPI", async () => {
    renderEdit(BASE);
    fireEvent.click(screen.getByRole("button", { name: "Add credential" }));
    fillNewOauthProfile();
    await selectOption("Transport Type", "OpenAPI Spec");
    const specInput = await screen.findByPlaceholderText("https://petstore3.swagger.io/api/v3/openapi.json");
    fireEvent.change(specInput, { target: { value: "https://example.com/openapi.json" } });
    await save();

    expect(Object.keys(await savedPayload())).not.toContain("additional_auth");
  });

  it("removes the stored profiles when the transport changes to OpenAPI, naming whoever still holds one", async () => {
    const body = {
      detail: {
        error: "MCP auth profiles are still granted. Remove the grants first.",
        grants: [{ kind: "key", name: "nightly-bot" }],
      },
    };
    vi.mocked(networking.updateMCPServer).mockRejectedValue(new ApiError("conflict", 409, body));
    renderEdit(WITH_PROFILE);
    await selectOption("Transport Type", "OpenAPI Spec");
    const specInput = await screen.findByPlaceholderText("https://petstore3.swagger.io/api/v3/openapi.json");
    fireEvent.change(specInput, { target: { value: "https://example.com/openapi.json" } });
    await save();

    expect((await savedPayload()).additional_auth).toEqual([]);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalled());
    expect(String(vi.mocked(toast.fromError).mock.calls[0][0])).toContain("key nightly-bot");
  });

  it("shows the server's refusal and the holders when a granted profile is removed", async () => {
    const body = {
      detail: {
        error: "MCP auth profiles are still granted. Remove the grants first.",
        grants: [
          { kind: "key", name: "nightly-bot" },
          { kind: "team", name: "platform" },
        ],
      },
    };
    vi.mocked(networking.updateMCPServer).mockRejectedValue(new ApiError("conflict", 409, body));
    renderEdit(WITH_PROFILE);
    fireEvent.click(screen.getByRole("button", { name: /^Remove auth profile 1/ }));
    await save();

    await waitFor(() => expect(toast.fromError).toHaveBeenCalled());
    const shown = String(vi.mocked(toast.fromError).mock.calls[0][0]);
    expect(shown).toContain("MCP auth profiles are still granted");
    expect(shown).toContain("Held by key nightly-bot, team platform.");
  });

  it("shows the server's 400 when it refuses a profile", async () => {
    const body = {
      detail: { error: "profile 'tickets-bots' changes its auth settings, so client_secret must be supplied" },
    };
    vi.mocked(networking.updateMCPServer).mockRejectedValue(new ApiError("refused", 400, body));
    renderEdit(WITH_PROFILE);
    change("Scopes", "tickets.read");
    await save();

    await waitFor(() => expect(toast.fromError).toHaveBeenCalled());
    expect(String(vi.mocked(toast.fromError).mock.calls[0][0])).toContain("client_secret must be supplied");
  });

  it("keeps profile edits across the OAuth redirect but never their secrets", async () => {
    const oauthServer = {
      ...BASE,
      auth_type: "oauth2",
      token_url: null,
      authorization_url: null,
      registration_url: null,
    };
    const beforeRedirect = renderEdit(oauthServer as MCPServer);
    fireEvent.click(screen.getByRole("button", { name: "Add credential" }));
    fillNewOauthProfile();
    act(() => oauthFlow.onBeforeRedirect?.());
    beforeRedirect.unmount();

    renderEdit(oauthServer as MCPServer);

    expect(await screen.findByLabelText("Profile ID")).toHaveValue("wiki-bots");
    expect(screen.getByLabelText("Token URL")).toHaveValue(TOKEN_URL);
    expect(screen.getByLabelText("Client ID")).toHaveValue("");
    expect(screen.getByLabelText("Client secret")).toHaveValue("");
  });

  describe("when the stored profiles cannot be read", () => {
    const UNREADABLE: MCPServer = { ...BASE, auth_profiles_unreadable: true };

    it("warns instead of offering the profile editor, keeping the default credential editable", () => {
      renderEdit({ ...UNREADABLE, auth_type: "bearer_token" });

      expect(screen.getByText("Auth profiles cannot be read")).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Add credential" })).not.toBeInTheDocument();
      expect(screen.getByText("default")).toBeInTheDocument();
      expect(screen.getByPlaceholderText(/Enter token or secret/)).toBeEnabled();
    });

    it.each([
      ["an unrelated edit", async () => change("Description", "renamed")],
      [
        "a switch to OpenAPI",
        async () => {
          await selectOption("Transport Type", "OpenAPI Spec");
          const spec = await screen.findByPlaceholderText("https://petstore3.swagger.io/api/v3/openapi.json");
          fireEvent.change(spec, { target: { value: "https://example.com/openapi.json" } });
        },
      ],
    ])("sends no additional_auth after %s", async (_name, edit) => {
      renderEdit(UNREADABLE);
      await edit();
      await save();

      expect(Object.keys(await savedPayload())).not.toContain("additional_auth");
    });

    it("drops profiles restored from an earlier OAuth redirect", async () => {
      const oauthServer = { ...BASE, auth_type: "oauth2", token_url: null, authorization_url: null };
      const beforeRedirect = renderEdit(oauthServer as MCPServer);
      fireEvent.click(screen.getByRole("button", { name: "Add credential" }));
      fillNewOauthProfile();
      act(() => oauthFlow.onBeforeRedirect?.());
      beforeRedirect.unmount();

      renderEdit({ ...oauthServer, auth_profiles_unreadable: true } as MCPServer);
      await save();

      expect(Object.keys(await savedPayload())).not.toContain("additional_auth");
    });
  });
});
