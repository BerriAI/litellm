import { afterEach, describe, expect, it, vi } from "vitest";
import { controlPlaneApi, discoverControlPlane } from "./controlPlane";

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

  it("sends same-origin cookies so an authenticating edge proxy lets discovery through", async () => {
    const edge = vi.fn(async (_url: string, init?: RequestInit) => {
      if (init?.credentials === "omit") throw new TypeError("Failed to fetch");
      return Response.json({ mode: "control_plane_api", control_plane_api_prefix: "/control-plane" });
    });
    vi.stubGlobal("fetch", edge);

    await expect(discoverControlPlane()).resolves.toMatchObject({ prefix: "/control-plane" });
    expect(edge).toHaveBeenCalledWith(
      "/litellm/.well-known/litellm-ui-config",
      expect.objectContaining({ credentials: "same-origin", redirect: "error" }),
    );
  });
});
