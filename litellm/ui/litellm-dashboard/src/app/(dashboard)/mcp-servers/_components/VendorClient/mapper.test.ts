import { describe, expect, it } from "vitest";
import type { DiscoverableMCPServer, MCPServer } from "@/components/mcp_tools/types";
import { toVendorClientUpdate } from "./mapper";
import { vendorClientSchema } from "./schema";

const server = { server_id: "server-a" } as MCPServer;
const preset = { oauth_client: { scopes: ["repos.read"] } } as DiscoverableMCPServer;
const typed = { tenantId: " tenant ", clientId: " client ", clientSecret: " value " };
const credentials = { client_id: "client", client_secret: "value" };

describe("vendor client update", () => {
  it("sends only the trimmed client for a vendor without tenants", () => {
    expect(toVendorClientUpdate(typed, false, server, preset)).toEqual({ server_id: "server-a", credentials });
  });

  it.each([
    ["the catalog's scopes", server, ["repos.read", "offline_access"]],
    [
      "the server's own scopes",
      { ...server, credentials: { scopes: ["own"] } } as MCPServer,
      ["own", "offline_access"],
    ],
  ])("points a Microsoft client at its tenant and stores %s", (_, target, scopes) => {
    const update = {
      server_id: "server-a",
      credentials: { ...credentials, scopes },
      authorization_url: "https://login.microsoftonline.com/tenant/oauth2/v2.0/authorize",
      token_url: "https://login.microsoftonline.com/tenant/oauth2/v2.0/token",
    };
    expect(toVendorClientUpdate(typed, true, target, preset)).toEqual(update);
  });

  it("needs a tenant only for Microsoft, and never accepts blanks", () => {
    const withoutTenant = { ...typed, tenantId: " " };
    expect(vendorClientSchema(false).safeParse(withoutTenant).success).toBe(true);
    expect(vendorClientSchema(true).safeParse(withoutTenant).success).toBe(false);
    expect(vendorClientSchema(false).safeParse({ ...typed, clientId: " " }).success).toBe(false);
  });
});
