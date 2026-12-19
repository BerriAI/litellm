import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";
import { catalogServerDraft } from "./catalogServerDraft";

const path = resolve(dirname(fileURLToPath(import.meta.url)), "../../../../../../../proxy/mcp_registry.json");
const { servers, stdio_launchers } = JSON.parse(readFileSync(path, "utf8")) as {
  servers: DiscoverableMCPServer[];
  stdio_launchers: Pick<DiscoverableMCPServer, "name" | "command" | "args" | "env_vars">[];
};

describe("bundled discovery presets", () => {
  it.each(servers.filter((server) => server.transport !== "stdio"))(
    "$name opens with its advertised connection and authentication",
    (server) => {
      const draft = catalogServerDraft(server);
      expect(draft).toMatchObject({
        server_name: server.name,
        transport: server.transport,
        auth_type: server.auth_type ?? null,
      });
      expect(draft.url).toBe(server.self_hosted ? undefined : server.url);
      if (server.oauth_client) expect(draft.credentials ?? {}).not.toHaveProperty("scopes");
      if (server.upstream_resource)
        expect(draft.credentials).toMatchObject({ upstream_resource: server.upstream_resource });
      const authMethod = server.oauth_client?.token_endpoint_auth_method;
      if (authMethod) expect(draft.credentials).toMatchObject({ token_endpoint_auth_method: authMethod });
    },
  );

  it.each(stdio_launchers)("$name supplies the stdio launch configuration", (server) => {
    const preset = servers.find((entry) => entry.name === server.name)!;
    const draft = catalogServerDraft({ ...preset, ...server, transport: "stdio" });
    const config = JSON.parse(String(draft.stdio_config));
    if (server.command) expect(config.command).toBe(server.command);
    else expect(config.command).toMatch(/^<.+>$/);
    if (server.args?.length) expect(config.args).toEqual(server.args);
    else expect(config.args).toEqual([expect.stringMatching(/^<.+>$/)]);
    expect(Object.keys(config.env ?? {})).toEqual((server.env_vars ?? []).map((variable) => variable.name));
  });
});
