import { afterEach, describe, expect, it, vi } from "vitest";
import { controlPlaneApi, discoverControlPlane, fleetDriftRowKey } from "./controlPlane";

describe("root-mounted control plane API", () => {
  afterEach(() => vi.unstubAllGlobals());

  it.each(["", "/gateway"])("discovers and signs in with server root %j", async (rootPath) => {
    const fetch = vi
      .fn()
      .mockResolvedValueOnce(
        Response.json({
          mode: "control_plane_api",
          server_root_path: rootPath,
          control_plane_api_prefix: "",
        }),
      )
      .mockResolvedValueOnce(Response.json({ access_token: "session" }));
    vi.stubGlobal("fetch", fetch);

    const discovery = await discoverControlPlane();
    expect(discovery?.prefix).toBe(rootPath);
    await expect(controlPlaneApi(discovery!.prefix).login("admin", "password")).resolves.toEqual({
      access_token: "session",
    });
    expect(fetch).toHaveBeenLastCalledWith(`${rootPath}/auth/login`, expect.objectContaining({ method: "POST" }));
  });

  it.each([undefined, "//other.test", "/../other"])("rejects invalid advertised prefix %j", async (prefix) => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        Response.json({
          mode: "control_plane_api",
          control_plane_api_prefix: prefix,
        }),
      ),
    );
    await expect(discoverControlPlane()).rejects.toThrow("not a same-origin path");
  });
});

describe("fleetDriftRowKey", () => {
  const item = (dataplane_id: string, regional_id: string) => ({
    kind: "team" as const,
    dataplane_id,
    regional_id,
    name: null,
    fleet_id: null,
    state: "unmanaged" as const,
    fields: [],
    error: null,
  });

  it("keeps objects apart when their ids contain colons", () => {
    expect(fleetDriftRowKey(item("east:1", "team"))).not.toBe(fleetDriftRowKey(item("east", "1:team")));
  });
});
