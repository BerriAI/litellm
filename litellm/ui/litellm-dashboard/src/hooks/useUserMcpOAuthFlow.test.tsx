import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import * as networking from "@/components/networking";
import { setSecureItem } from "@/utils/secureStorage";
import { OAuthClientMissingError } from "@/components/mcp_tools/types";
import { pendingUserMcpOAuthServerId, useUserMcpOAuthFlow } from "./useUserMcpOAuthFlow";

vi.mock("@/components/networking", () => ({
  exchangeMcpOAuthToken: vi.fn(),
  storeMCPOAuthUserCredential: vi.fn(),
  registerMcpOAuthClient: vi.fn(),
  buildMcpOAuthAuthorizeUrl: vi.fn(),
  getProxyBaseUrl: () => "",
  serverRootPath: "",
}));
vi.mock("@/lib/toast", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

describe("user OAuth granted scopes", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.sessionStorage.clear();
    const flowState = {
      state: "callback-state",
      codeVerifier: "verifier",
      serverId: "server-1",
      redirectUri: "https://app.example/callback",
      scopes: ["tools.write"],
    };
    setSecureItem("litellm-user-mcp-oauth-flow-state", JSON.stringify(flowState));
    setSecureItem(
      "litellm-user-mcp-oauth-result",
      JSON.stringify({
        state: "callback-state",
        code: "provider-code",
      }),
    );
  });

  it.each([
    ["tools.read tools.write", ["tools.read", "tools.write"]],
    ["tools.read", ["tools.read"]],
    ["", []],
    [undefined, ["tools.write"]],
  ])("persists the actual grant %s after reconnect", async (scope, expected) => {
    vi.mocked(networking.exchangeMcpOAuthToken).mockResolvedValue({
      access_token: "vendor-token",
      refresh_token: "vendor-refresh",
      scope,
    });
    const onSuccess = vi.fn();
    const { result } = renderHook(() =>
      useUserMcpOAuthFlow({
        accessToken: "caller",
        serverId: "server-1",
        onSuccess,
      }),
    );
    await waitFor(() => expect(result.current.status).toBe("success"));
    const expectedCredential = {
      access_token: "vendor-token",
      refresh_token: "vendor-refresh",
      expires_in: undefined,
      scopes: expected,
    };
    expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledExactlyOnceWith(
      "caller",
      "server-1",
      expectedCredential,
    );
    expect(onSuccess).toHaveBeenCalledOnce();
  });

  it("finishes without a second save when the token relay already stored the credential", async () => {
    vi.mocked(networking.exchangeMcpOAuthToken).mockResolvedValue({
      access_token: "vendor-token",
      litellm_credential_stored: true,
    });
    const onSuccess = vi.fn();
    const { result } = renderHook(() =>
      useUserMcpOAuthFlow({ accessToken: "caller", serverId: "server-1", onSuccess }),
    );

    await waitFor(() => expect(result.current.status).toBe("success"));
    expect(networking.storeMCPOAuthUserCredential).not.toHaveBeenCalled();
    expect(onSuccess).toHaveBeenCalledOnce();
  });

  it("keeps the returned login until there is a token to save it with", async () => {
    vi.mocked(networking.exchangeMcpOAuthToken).mockResolvedValue({
      access_token: "vendor-token",
      refresh_token: "vendor-refresh",
    });
    const onSuccess = vi.fn();
    const { result, rerender } = renderHook(
      ({ accessToken }) => useUserMcpOAuthFlow({ accessToken, serverId: "server-1", onSuccess }),
      { initialProps: { accessToken: "" } },
    );

    expect(networking.exchangeMcpOAuthToken).not.toHaveBeenCalled();
    expect(pendingUserMcpOAuthServerId()).toBe("server-1");

    rerender({ accessToken: "caller" });

    await waitFor(() => expect(result.current.status).toBe("success"));
    expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledWith("caller", "server-1", expect.anything());
    expect(onSuccess).toHaveBeenCalledOnce();
  });
});

describe("pending user OAuth return", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    setSecureItem("litellm-user-mcp-oauth-flow-state", JSON.stringify({ serverId: "server-1" }));
  });

  it("names the server whose login came back", () => {
    setSecureItem("litellm-user-mcp-oauth-result", JSON.stringify({ code: "provider-code" }));

    expect(pendingUserMcpOAuthServerId()).toBe("server-1");
  });

  it("names nothing while the login has not come back", () => {
    expect(pendingUserMcpOAuthServerId()).toBeNull();
  });
});

describe("user sign-in without a vendor client", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.sessionStorage.clear();
  });

  it("stops and explains instead of leaving for the vendor", async () => {
    vi.mocked(networking.registerMcpOAuthClient).mockRejectedValue(
      new OAuthClientMissingError("github needs an OAuth client"),
    );
    const { result } = renderHook(() =>
      useUserMcpOAuthFlow({ accessToken: "caller", serverId: "server-1", onSuccess: vi.fn() }),
    );
    await act(() => result.current.startOAuthFlow());
    expect(result.current.error).toBe("github needs an OAuth client");
    expect(networking.buildMcpOAuthAuthorizeUrl).not.toHaveBeenCalled();
  });
});
