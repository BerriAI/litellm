import { describe, expect, it } from "vitest";
import type { MCPServer, MCPToolset } from "@/components/mcp_tools/types";
import {
  authProfileGrantEntry,
  authProfileGrantsUnreadable,
  grantChoiceFor,
  grantableProfileIds,
  parseAuthProfileGrants,
  permissionWithGrants,
  profileServers,
  reachableServers,
  sameProfileId,
  unresolvedGrantServers,
  withServerProfile,
  type McpLevel,
} from "./mcpAuthProfileGrants";

const server = (serverId: string, overrides: Partial<MCPServer> = {}): MCPServer => ({
  server_id: serverId,
  server_name: serverId,
  created_at: "",
  created_by: "",
  updated_at: "",
  updated_by: "",
  ...overrides,
});

const withProfiles = (serverId: string, ...ids: string[]): MCPServer =>
  server(serverId, { additional_auth: ids.map((id) => ({ id, auth_type: "bearer_token" as const })) });

const tickets = withProfiles("tickets", "bots", "readers");
const wiki = withProfiles("wiki", "bots");
const plain = server("plain");

const level = (overrides: Partial<McpLevel> = {}): McpLevel => ({
  servers: [],
  accessGroups: [],
  toolsets: [],
  toolPermissions: {},
  groupServerIds: [],
  ...overrides,
});

describe("parseAuthProfileGrants", () => {
  it.each([
    ["a map of strings", { tickets: "bots" }, { tickets: "bots" }],
    ["an empty map", {}, {}],
    ["null", null, undefined],
    ["undefined", undefined, undefined],
    ["the unreadable marker", "unreadable", undefined],
    ["a list", ["bots"], undefined],
    ["a map with a non-string profile", { tickets: 3 }, undefined],
  ])("reads %s", (_name, value, expected) => {
    expect(parseAuthProfileGrants(value)).toEqual(expected);
  });

  it("recognises only the unreadable marker as unreadable", () => {
    expect([
      authProfileGrantsUnreadable("unreadable"),
      authProfileGrantsUnreadable({}),
      authProfileGrantsUnreadable(null),
    ]).toEqual([true, false, false]);
  });
});

describe("grantableProfileIds and profileServers", () => {
  it("offers the ids of an active server and nothing for one still awaiting review", () => {
    const pending = { ...tickets, approval_status: "pending_review" as const };
    expect([grantableProfileIds(tickets), grantableProfileIds(pending), grantableProfileIds(plain)]).toEqual([
      ["bots", "readers"],
      [],
      [],
    ]);
  });

  it("keeps only the servers that have a profile", () => {
    expect(profileServers([tickets, plain, wiki]).map((s) => s.server_id)).toEqual(["tickets", "wiki"]);
  });

  it("also keeps a server without profiles when its saved grant names one that is gone", () => {
    const servers = profileServers([tickets, plain], { plain: "bots" });
    expect(servers.map((s) => s.server_id)).toEqual(["tickets", "plain"]);
  });

  it("also keeps a server without profiles when its saved grant is default", () => {
    const servers = profileServers([tickets, plain], { plain: "default" });
    expect(servers.map((s) => s.server_id)).toEqual(["tickets", "plain"]);
  });

  it.each(["pending_review", "rejected"] as const)("gives a server that is %s no row, saved grant or not", (status) => {
    const waiting = { ...tickets, approval_status: status };
    expect(profileServers([waiting, wiki], { tickets: "bots" }).map((s) => s.server_id)).toEqual(["wiki"]);
  });
});

describe("grantChoiceFor", () => {
  it.each([
    ["no entry for the server", {}, { kind: "inherit" }],
    ["the default credential", { tickets: "default" }, { kind: "default" }],
    ["the default credential in any case", { tickets: "DEFAULT" }, { kind: "default" }],
    ["a listed profile", { tickets: "bots" }, { kind: "profile", id: "bots" }],
    [
      "a listed profile in another case, shown as the server spells it",
      { tickets: "BOTS" },
      { kind: "profile", id: "bots" },
    ],
    ["a profile the server no longer lists", { tickets: "gone" }, { kind: "unavailable", id: "gone" }],
    ["an entry for another server only", { wiki: "bots" }, { kind: "inherit" }],
  ])("reads %s", (_name, grants, expected) => {
    expect(grantChoiceFor(grants, tickets)).toEqual(expected);
  });

  it.each(["pending_review", "rejected"] as const)(
    "calls a saved profile awaiting review, not gone and never the default, when its server is %s",
    (status) => {
      const waiting = { ...tickets, approval_status: status };
      expect(grantChoiceFor({ tickets: "bots" }, waiting)).toEqual({ kind: "awaiting_review", id: "bots" });
    },
  );

  it("reads an approved server as any other", () => {
    const approved = { ...tickets, approval_status: "approved" as const };
    expect(grantChoiceFor({ tickets: "bots" }, approved)).toEqual({ kind: "profile", id: "bots" });
  });
});

describe("unresolvedGrantServers", () => {
  const waiting = { ...wiki, approval_status: "pending_review" as const };

  it("lists the reachable servers whose saved profile is gone, and not ones that merely wait for review", () => {
    const grants = { tickets: "gone", wiki: "bots", plain: "default" };
    expect(unresolvedGrantServers(grants, [tickets, waiting, plain]).map((s) => s.server_id)).toEqual(["tickets"]);
  });

  it.each([
    ["no grants", undefined, [tickets]],
    ["servers still loading", { tickets: "gone" }, undefined],
    ["only listed profiles", { tickets: "BOTS" }, [tickets]],
  ])("finds nothing for %s", (_name, grants, servers) => {
    expect(unresolvedGrantServers(grants, servers)).toEqual([]);
  });
});

describe("withServerProfile", () => {
  it.each([
    ["sets a profile", { wiki: "bots" }, "readers", { wiki: "bots", tickets: "readers" }],
    ["replaces a profile", { tickets: "bots" }, "readers", { tickets: "readers" }],
    ["sets the default explicitly", {}, "default", { tickets: "default" }],
    ["removes the entry for null", { tickets: "bots", wiki: "bots" }, null, { wiki: "bots" }],
  ])("%s", (_name, grants, profile, expected) => {
    expect(withServerProfile(grants, tickets, profile)).toEqual(expected);
  });

  it("does not change the grants it was given", () => {
    const grants = { tickets: "bots" };
    withServerProfile(grants, tickets, null);
    expect(grants).toEqual({ tickets: "bots" });
  });
});

describe("sameProfileId", () => {
  it("ignores case, as the server does", () => {
    expect([sameProfileId("Bots", "bots"), sameProfileId("bots", "readers")]).toEqual([true, false]);
  });
});

describe("reachableServers", () => {
  const all = [
    server("a", { mcp_access_groups: ["ops"] }),
    server("b"),
    server("c", { allow_all_keys: true }),
    server("d", { mcp_access_groups: ["ops"] }),
  ];
  const toolsets: readonly MCPToolset[] = [
    { toolset_id: "ts1", toolset_name: "set one", tools: [{ server_id: "b", tool_name: "t" }] },
  ];
  const ids = (own: McpLevel, team?: McpLevel) => {
    const reach = { all, toolsets, own, team };
    return reachableServers(reach).map((reached) => reached.server_id);
  };

  it.each([
    ["a direct selection", level({ servers: ["a"] }), undefined, ["a", "c"]],
    ["an access group", level({ accessGroups: ["ops"] }), undefined, ["a", "c", "d"]],
    ["a toolset", level({ toolsets: ["ts1"] }), undefined, ["b", "c"]],
    ["a server named only under tool permissions", level({ toolPermissions: { b: ["t"] } }), undefined, ["b", "c"]],
    ["every proxy server", level({ servers: ["all-proxy-mcpservers"] }), undefined, ["a", "b", "c", "d"]],
    [
      "every proxy server narrowed by the team",
      level({ servers: ["all-proxy-mcpservers"] }),
      level({ servers: ["b"] }),
      ["b", "c"],
    ],
    ["a unified access group's servers", level({ groupServerIds: ["b"] }), undefined, ["b", "c"]],
    ["the team's unified access group when the key picks none", level(), level({ groupServerIds: ["a"] }), ["a", "c"]],
    [
      "a unified group server the team does not list, which is a grant on top of the team",
      level({ groupServerIds: ["a", "b"] }),
      level({ servers: ["b"] }),
      ["a", "b", "c"],
    ],
    [
      "a unified group server beside the team's servers when the key picks none",
      level({ groupServerIds: ["d"] }),
      level({ servers: ["a"] }),
      ["a", "c", "d"],
    ],
    [
      "the overlap of key and team, plus the key's unified group server",
      level({ servers: ["b"], groupServerIds: ["d"] }),
      level({ servers: ["a", "b"] }),
      ["b", "c", "d"],
    ],
    [
      "only the key's unified group server under a team set to no servers",
      level({ servers: ["b"], groupServerIds: ["d"] }),
      level({ servers: ["no-mcp-servers"] }),
      ["c", "d"],
    ],
    ["nothing selected", level(), undefined, ["c"]],
    ["the no-servers marker, which also shuts out open servers", level({ servers: ["no-mcp-servers"] }), undefined, []],
    ["the team's servers when the key picks none", level(), level({ servers: ["b"] }), ["b", "c"]],
    [
      "nothing of its own under a team set to no servers, though the key picks servers",
      level({ servers: ["a"] }),
      level({ servers: ["no-mcp-servers"] }),
      ["c"],
    ],
    [
      "nothing of the team's when the key picks none and the team is set to no servers",
      level(),
      level({ servers: ["no-mcp-servers"] }),
      ["c"],
    ],
    ["the key's servers when the team picks none", level({ servers: ["a"] }), level(), ["a", "c"]],
    ["the overlap when both pick", level({ accessGroups: ["ops"] }), level({ servers: ["a", "b"] }), ["a", "c"]],
    ["no overlap between key and team", level({ servers: ["a"] }), level({ servers: ["b"] }), ["c"]],
  ])("reaches %s", (_name, own, team, expected) => {
    expect(ids(own, team)).toEqual(expected);
  });
});

describe("authProfileGrantEntry", () => {
  const reached = [tickets, wiki, plain];
  const entry = (overrides: Partial<Parameters<typeof authProfileGrantEntry>[0]> = {}) => {
    const request = { canGrant: true, grants: {}, reachedServers: reached, ...overrides };
    return authProfileGrantEntry(request);
  };

  it.each([
    ["the caller may not grant", { canGrant: false, grants: { tickets: "bots" } }],
    ["the reachable servers are still loading", { reachedServers: undefined, grants: { tickets: "bots" } }],
    ["the form holds no grants", { grants: undefined }],
    ["nothing changed from the stored grants", { grants: { tickets: "bots" }, loadedGrants: { tickets: "bots" } }],
    ["only the case of a stored profile changed", { grants: { tickets: "BOTS" }, loadedGrants: { tickets: "bots" } }],
    ["no one chose anything", { grants: {} }],
    [
      "an unrelated save leaves a stored default on a server without profiles",
      { grants: { plain: "default" }, loadedGrants: { plain: "default" } },
    ],
    [
      "an unrelated save leaves a stored grant no longer reachable, since only a change prunes it",
      { grants: { ghost: "bots" }, loadedGrants: { ghost: "bots" }, registry: [...reached, server("ghost")] },
    ],
  ])("omits the key when %s", (_name, overrides) => {
    expect(entry(overrides)).toEqual({});
  });

  it.each([
    ["a new choice", { grants: { tickets: "bots" } }, { tickets: "bots" }],
    ["the explicit default", { grants: { tickets: "default" } }, { tickets: "default" }],
    ["a changed choice", { grants: { tickets: "readers" }, loadedGrants: { tickets: "bots" } }, { tickets: "readers" }],
    ["clearing the only choice, which sends an empty map", { grants: {}, loadedGrants: { tickets: "bots" } }, {}],
    [
      "a choice for a reachable server without profiles, and drops one for a server not reached",
      { grants: { tickets: "bots", plain: "default", ghost: "y" } },
      { tickets: "bots", plain: "default" },
    ],
  ])("sends %s", (_name, overrides, expected) => {
    expect(entry(overrides)).toEqual({ mcp_auth_profiles: expected });
  });

  describe("saved choices for servers the page cannot see", () => {
    const loaded = { tickets: "bots", elsewhere: "ops", old: "bots" };

    it("keeps a stored choice for a server missing from the loaded registry", () => {
      const result = entry({ grants: { tickets: "readers" }, loadedGrants: loaded, registry: reached });
      expect(result).toEqual({ mcp_auth_profiles: { elsewhere: "ops", old: "bots", tickets: "readers" } });
    });

    it("drops a stored choice for a registry server that is no longer reachable, since the proxy refuses those", () => {
      const registry = [...reached, server("old"), server("elsewhere")];
      const request = { grants: loaded, loadedGrants: loaded, registry, reachChanged: true };
      expect(entry(request)).toEqual({ mcp_auth_profiles: { tickets: "bots" } });
    });

    it("keeps a stored default on a server without profiles when another choice changes", () => {
      const result = entry({ grants: { plain: "default", tickets: "bots" }, loadedGrants: { plain: "default" } });
      expect(result).toEqual({ mcp_auth_profiles: { plain: "default", tickets: "bots" } });
    });

    it("prunes a stored grant the caller can no longer reach once the reach changed, and keeps the rest", () => {
      const stored = { tickets: "bots", ghost: "bots" };
      const request = {
        grants: stored,
        loadedGrants: stored,
        registry: [...reached, server("ghost")],
        reachChanged: true,
      };
      expect(entry(request)).toEqual({ mcp_auth_profiles: { tickets: "bots" } });
    });

    it("keeps a grant on a unified group server through a reach change, since the proxy still admits it", () => {
      const all = [tickets, wiki, plain];
      const own = level({ groupServerIds: ["tickets"] });
      const team = level({ servers: ["wiki"] });
      const reach = { all, toolsets: [], own, team };
      const reachedServers = reachableServers(reach);
      const stored = { tickets: "bots" };
      const request = { grants: stored, loadedGrants: stored, reachedServers, registry: all, reachChanged: true };
      expect(entry(request)).toEqual({});
    });

    it("sends nothing after a reach change that leaves every stored grant reachable", () => {
      const stored = { tickets: "bots" };
      expect(entry({ grants: stored, loadedGrants: stored, reachChanged: true })).toEqual({});
    });

    it("keeps every stored choice it cannot place when no registry is given", () => {
      const result = entry({ grants: { tickets: "readers" }, loadedGrants: loaded });
      expect(result).toEqual({ mcp_auth_profiles: { elsewhere: "ops", old: "bots", tickets: "readers" } });
    });

    it("does not send a profile its server no longer lists, which the proxy would refuse", () => {
      const result = entry({ grants: { tickets: "gone", wiki: "bots" }, loadedGrants: { tickets: "gone" } });
      expect(result).toEqual({ mcp_auth_profiles: { wiki: "bots" } });
    });

    it("does not carry a stored dangling profile of another server into a change", () => {
      const request = { grants: { tickets: "bots", wiki: "gone" }, loadedGrants: { wiki: "gone" } };
      expect(entry(request)).toEqual({ mcp_auth_profiles: { tickets: "bots" } });
    });

    it.each(["default", "bots"])("does not send a grant, even %s, for a server awaiting review", (profile) => {
      const waiting = { ...tickets, approval_status: "pending_review" as const };
      const request = { grants: { tickets: profile, wiki: "bots" }, reachedServers: [waiting, wiki, plain] };
      expect(entry(request)).toEqual({ mcp_auth_profiles: { wiki: "bots" } });
    });

    it("sends nothing for an explicit default on a server awaiting review", () => {
      const waiting = { ...tickets, approval_status: "pending_review" as const };
      expect(entry({ grants: { tickets: "default" }, reachedServers: [waiting] })).toEqual({});
    });
  });
});

describe("permissionWithGrants", () => {
  const stored = { mcp_servers: ["tickets"], mcp_auth_profiles: { tickets: "bots" } };

  it.each([
    {
      name: "drops the stored grants from a form permission built from the stored one",
      form: stored,
      entry: {},
      expected: { mcp_servers: ["tickets"] },
    },
    {
      name: "drops the unreadable marker from a form permission built from the stored one",
      form: { mcp_auth_profiles: "unreadable" },
      entry: {},
      expected: {},
    },
    {
      name: "sends no permission when the form built none and no grant changed",
      form: undefined,
      entry: {},
      expected: undefined,
    },
    {
      name: "puts the new grants over the form permission",
      form: { mcp_servers: ["a"] },
      entry: { mcp_auth_profiles: { a: "bots" } },
      expected: { mcp_servers: ["a"], mcp_auth_profiles: { a: "bots" } },
    },
    {
      name: "puts the new grants over the stored permission when the form built none",
      form: undefined,
      entry: { mcp_auth_profiles: {} },
      expected: { mcp_servers: ["tickets"], mcp_auth_profiles: {} },
    },
  ])("$name", ({ form, entry, expected }) => {
    expect(permissionWithGrants(form, stored, entry)).toEqual(expected);
  });
});
