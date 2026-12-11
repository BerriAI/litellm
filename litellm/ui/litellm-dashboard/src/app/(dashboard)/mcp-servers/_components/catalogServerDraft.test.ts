import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";
import { catalogServerDraft } from "./catalogServerDraft";

const path = resolve(dirname(fileURLToPath(import.meta.url)), "../../../../../../../proxy/mcp_registry.json");
const { servers } = JSON.parse(readFileSync(path, "utf8")) as { servers: DiscoverableMCPServer[] };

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
      if (server.oauth_client) expect(draft.credentials).toEqual({ scopes: server.oauth_client.scopes });
    },
  );

  it.each(servers.filter((server) => server.command))("$name supplies the stdio launch configuration", (server) => {
    const draft = catalogServerDraft(server);
    const config = JSON.parse(String(draft.stdio_config));
    expect(config.command).toBe(server.command);
    expect(config.args).toEqual(server.args);
    expect(Object.keys(config.env ?? {})).toEqual((server.env_vars ?? []).map((variable) => variable.name));
  });

  it.each(servers.filter((server) => server.manual_setup))("$name asks for its custom command", (server) => {
    const draft = catalogServerDraft(server);
    expect(draft.transport).toBe("stdio");
    expect(draft.stdio_config).toBeUndefined();
  });
});
