import { fireEvent, render, screen } from "@testing-library/react";
import { useMemo } from "react";
import { describe, expect, it, vi } from "vitest";

import type * as MountedForm from "@/components/common_components/MountedFormField";
import { AUTH_TYPE, type DiscoverableMCPServer, type MCPServer } from "@/components/mcp_tools/types";

import CreateMCPServer from "./CreateMCPServer";
import { EVERY_GROUP, groupOfField } from "./mcpAccess";
import MCPServerEdit from "./mcp_server_edit";

const registered = vi.hoisted(() => new Set<string>());

vi.mock("@/components/common_components/MountedFormField", async (importOriginal) => {
  const actual = await importOriginal<typeof MountedForm>();
  const useRecordingRegistry = () => {
    const registry = actual.useMountRegistry();
    return useMemo<MountedForm.MountRegistry>(
      () => ({
        ...registry,
        register: (name) => {
          registered.add([name].flat().join("."));
          return registry.register(name);
        },
      }),
      [registry],
    );
  };
  return { ...actual, useMountRegistry: useRecordingRegistry };
});

vi.mock("@/components/networking", () => ({
  fetchOpenAPIRegistry: vi.fn().mockResolvedValue({ apis: [] }),
  listMCPTools: vi.fn().mockResolvedValue({ tools: [], error: null }),
  testMCPToolsListRequest: vi.fn().mockResolvedValue({ tools: [], error: null }),
}));

vi.mock("@/hooks/useMcpOAuthFlow", () => ({
  useMcpOAuthFlow: () => ({ startOAuthFlow: vi.fn(), status: "idle", error: null, reset: vi.fn() }),
}));

const SERVER: MCPServer = {
  server_id: "srv_1",
  server_name: "srv",
  transport: "http",
  url: "https://example.com/mcp",
  auth_type: "none",
  extra_headers: ["Authorization"],
  created_at: "2024-01-01T00:00:00Z",
  created_by: "user-1",
  updated_at: "2024-01-01T00:00:00Z",
  updated_by: "user-1",
};

const SHAPES: readonly Partial<MCPServer>[] = [
  ...Object.values(AUTH_TYPE).map((auth_type) => ({ auth_type })),
  { auth_type: AUTH_TYPE.OAUTH2, oauth2_flow: "client_credentials" },
  { auth_type: AUTH_TYPE.OAUTH2_TOKEN_EXCHANGE, token_exchange_profile: "entra_obo" },
  { transport: "stdio" },
  { spec_path: "https://example.com/openapi.json" },
];

const showEveryField = () =>
  screen.queryAllByRole("switch", { checked: false }).forEach((toggle) => fireEvent.click(toggle));

const editForm = (shape: Partial<MCPServer>) => (
  <MCPServerEdit
    mcpServer={{ ...SERVER, ...shape }}
    accessToken="test-token"
    onCancel={vi.fn()}
    onSuccess={vi.fn()}
    availableAccessGroups={[]}
  />
);

const createForm = ({ spec_path, transport, auth_type }: Partial<MCPServer>) => {
  const prefill: DiscoverableMCPServer = {
    name: "srv",
    title: "srv",
    description: "",
    category: "",
    transport: spec_path ? "openapi" : transport ?? "http",
    auth_type: auth_type ?? "none",
  };
  return (
    <CreateMCPServer
      userRole="Admin"
      accessToken="test-token"
      onCreateSuccess={vi.fn()}
      isModalVisible
      setModalVisible={vi.fn()}
      availableAccessGroups={[]}
      prefillData={prefill}
    />
  );
};

describe("the settings the create and edit forms submit", () => {
  it("each belong to the group the server asks for", { timeout: 60_000 }, async () => {
    for (const form of SHAPES.flatMap((shape) => [editForm(shape), createForm(shape)])) {
      const { unmount } = render(form);
      showEveryField();
      unmount();
    }

    const names = [...registered].sort();
    const groups = Object.fromEntries(
      [...EVERY_GROUP].map((group) => [group, names.filter((name) => groupOfField(name) === group)]),
    );
    const expected = {
      limits: ["max_concurrent_requests", "rpm"],
      metadata: ["description"],
      connection: ["byok_api_key_help_url", "byok_description", "source_url"],
      at_creation: [
        "alias",
        "audience",
        "auth_type",
        "authorization_url",
        "available_on_public_internet",
        "credentials.auth_value",
        "credentials.aws_access_key_id",
        "credentials.aws_region_name",
        "credentials.aws_role_name",
        "credentials.aws_secret_access_key",
        "credentials.aws_service_name",
        "credentials.aws_session_name",
        "credentials.aws_session_token",
        "credentials.client_assertion_signing_alg",
        "credentials.client_id",
        "credentials.client_private_key",
        "credentials.client_private_key_id",
        "credentials.client_secret",
        "credentials.id_jag_resource",
        "credentials.id_jag_resource_token_endpoint",
        "credentials.scopes",
        "credentials.token_endpoint_auth_method",
        "credentials.upstream_resource",
        "credentials.upstream_token_header",
        "dcr_bridge",
        "env_vars",
        "is_byok",
        "issuer",
        "oauth_flow_type",
        "registration_url",
        "server_name",
        "static_headers",
        "token_url",
        "transport",
        "url",
      ],
      proxy_admin: [
        "allow_all_keys",
        "args",
        "authorization_servers",
        "command",
        "delegate_auth_to_upstream",
        "env_json",
        "extra_headers",
        "mcp_access_groups",
        "oauth_passthrough",
        "spec_path",
        "stdio_config",
        "subject_token_type",
        "token_exchange_endpoint",
        "token_exchange_profile",
        "token_storage_ttl_seconds",
        "token_validation_json",
      ],
    };
    expect(groups).toEqual(expected);
  });
});
