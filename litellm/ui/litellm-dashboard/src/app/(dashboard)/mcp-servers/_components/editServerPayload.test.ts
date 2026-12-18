import { describe, expect, it } from "vitest";
import type { MCPServer } from "@/components/mcp_tools/types";
import { buildEditServerPayload, type EditServerFormValues, type EditServerUiState } from "./editServerPayload";
import { baseUi } from "./editServerPayload.differential.cases";
import { mapMcpEditDefaults } from "./mapper";

const EDIT_FORM_VALUES: EditServerFormValues = {
  server_name: "srv",
  alias: "srv_alias",
  description: "a server",
  transport: "http",
  url: "https://example.com/mcp",
  auth_type: "none",
  mcp_access_groups: [],
  extra_headers: [],
  static_headers: [],
  env_vars: [],
  allow_all_keys: false,
  available_on_public_internet: true,
};

describe("buildEditServerPayload identity binding signing keys", () => {
  const PINNED = { keys: [{ kty: "RSA", kid: "key-1", n: "modulus", e: "AQAB" }] };
  const ROTATED = { keys: [{ kty: "RSA", kid: "key-2", n: "another-modulus", e: "AQAB" }] };
  const BINDING = { mode: "enforce", issuer: "https://idp.example", audiences: ["client"], caller_field: "user_id" };
  const uiFor = (binding: MCPServer["oauth_identity_binding"]): EditServerUiState => ({
    ...baseUi,
    mcpServer: { ...baseUi.mcpServer, oauth_identity_binding: binding },
  });
  const payloadFor = (jwksJson: string | undefined, binding: MCPServer["oauth_identity_binding"]) => {
    const result = buildEditServerPayload(
      { ...EDIT_FORM_VALUES, oauth_identity_binding_jwks_json: jwksJson },
      uiFor(binding),
    );
    if (result.kind !== "ok") throw new Error(`Expected valid MCP server payload, got ${result.kind}`);
    return result.payload;
  };
  const loadedKeysJson = mapMcpEditDefaults(uiFor({ ...BINDING, jwks: PINNED }).mcpServer)
    .oauth_identity_binding_jwks_json as string;

  it("replaces only the pinned keys and keeps every other binding field", () => {
    const payload = payloadFor(JSON.stringify(ROTATED), { ...BINDING, jwks: PINNED });

    expect(payload.oauth_identity_binding).toStrictEqual({ ...BINDING, jwks: ROTATED });
    expect(payload).not.toHaveProperty("oauth_identity_binding_jwks_json");
  });

  it("pins keys on a binding that had none", () => {
    expect(payloadFor(JSON.stringify(PINNED), BINDING).oauth_identity_binding).toStrictEqual({
      ...BINDING,
      jwks: PINNED,
    });
  });

  it("clears the pinned keys when the field is emptied", () => {
    expect(payloadFor("  ", { ...BINDING, jwks: PINNED }).oauth_identity_binding).toStrictEqual({
      ...BINDING,
      jwks: null,
    });
  });

  it.each([
    ["the loaded keys are saved untouched", loadedKeysJson, { ...BINDING, jwks: PINNED }],
    ["the field is not mounted", undefined, { ...BINDING, jwks: PINNED }],
    ["an empty field is saved on a binding without keys", "", BINDING],
    ["the server has no identity binding", JSON.stringify(PINNED), null],
  ])("leaves the binding off the wire when %s", (_label, jwksJson, binding) => {
    const payload = payloadFor(jwksJson, binding);

    expect(payload).not.toHaveProperty("oauth_identity_binding");
    expect(payload).not.toHaveProperty("oauth_identity_binding_jwks_json");
  });

  it("refuses text that is not JSON", () => {
    expect(
      buildEditServerPayload({ ...EDIT_FORM_VALUES, oauth_identity_binding_jwks_json: "{not json" }, uiFor(BINDING)),
    ).toStrictEqual({ kind: "invalid_identity_binding_jwks_json" });
  });
});
