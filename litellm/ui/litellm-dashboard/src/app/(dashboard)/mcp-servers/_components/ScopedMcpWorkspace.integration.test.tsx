import { cleanup, renderWithProviders, screen, testQueryClient } from "@/../tests/test-utils";
import { afterEach, expect, it, vi } from "vitest";
import { ScopedMcpWorkspace } from "./ScopedMcpWorkspace";

vi.mock("@/contexts/AuthContext", () => ({ useAuth: () => ({ token: "signed-session" }) }));
vi.mock("@/utils/jwtUtils", () => ({
  decodeToken: () => ({ user_id: "operator", user_role: "mcp_operator", key: "test-key" }),
}));
vi.mock("@/lib/http/runtime", () => ({
  getRequestBaseUrl: () => "http://proxy.example",
  getAuthHeaderName: () => "Authorization",
  getAuthToken: () => null,
  reportError: () => {},
}));

afterEach(() => {
  cleanup();
  testQueryClient.clear();
  vi.unstubAllGlobals();
});

it("blocks an audit deep link before fetching and shows only authorized workspace controls", async () => {
  const fetchApi = vi.fn(async (input: Request | string) => {
    const path = new URL(typeof input === "string" ? input : input.url).pathname;
    if (path.endsWith("/management-capabilities"))
      return Response.json({ enabled: true, scoped: true, permissions: ["mcp.workspace.read", "mcp.inventory.read"] });
    if (path.endsWith("/server"))
      return Response.json([
        {
          server_id: "one",
          server_name: "Inventory server",
          transport: "http",
          source: "database",
          approval_status: "active",
        },
      ]);
    throw new Error(`Unexpected request: ${path}`);
  });
  vi.stubGlobal("fetch", fetchApi);
  renderWithProviders(<ScopedMcpWorkspace />, { searchParams: "?tab=audit&event=private-id" });

  expect(await screen.findByRole("button", { name: "Inventory server" })).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: /audit|add server/i })).not.toBeInTheDocument();
  expect(fetchApi.mock.calls.map(([input]) => new URL(typeof input === "string" ? input : input.url).pathname)).toEqual(
    ["/v1/mcp/management-capabilities", "/v1/mcp/server"],
  );
});

it("fails closed when a cached role no longer has workspace access", async () => {
  const fetchApi = vi.fn(async () => Response.json({ detail: "Forbidden" }, { status: 403 }));
  vi.stubGlobal("fetch", fetchApi);
  renderWithProviders(<ScopedMcpWorkspace />, { searchParams: "?tab=audit" });

  expect(await screen.findByRole("alert")).toHaveTextContent("MCP management access is unavailable.");
  expect(screen.queryByRole("navigation", { name: "MCP sections" })).not.toBeInTheDocument();
  expect(fetchApi).toHaveBeenCalledTimes(1);
});
