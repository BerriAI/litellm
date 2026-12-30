import { afterEach, describe, expect, it, vi } from "vitest";
import { controlPlaneApi, discoverControlPlane } from "./controlPlane";

describe("root-mounted control plane API", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("preserves same-origin authentication during dashboard discovery", async () => {
    const fetch = vi.fn<typeof globalThis.fetch>().mockImplementation(async (_input, init) => {
      if (init?.credentials !== "same-origin") {
        return new Response(null, { status: 401 });
      }

      return Response.json({ mode: "proxy" });
    });

    vi.stubGlobal("fetch", fetch);

    await expect(discoverControlPlane()).resolves.toBeNull();

    expect(fetch).toHaveBeenCalledWith(
      "/litellm/.well-known/litellm-ui-config",
      expect.objectContaining({
        credentials: "same-origin",
        redirect: "error",
      }),
    );
  });

  it("keeps credentials omitted from control plane API requests", async () => {
    const fetch = vi.fn().mockResolvedValue(Response.json({ access_token: "session" }));

    vi.stubGlobal("fetch", fetch);

    await controlPlaneApi("").login("admin", "password");

    expect(fetch).toHaveBeenCalledWith(
      "/auth/login",
      expect.objectContaining({
        credentials: "omit",
        redirect: "error",
      }),
    );
  });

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
