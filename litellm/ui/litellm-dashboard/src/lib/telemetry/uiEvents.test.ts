import { afterEach, describe, expect, it, vi } from "vitest";
import { queryClient } from "@/contexts/ReactQueryProvider";
import { backgroundFetchClient } from "@/lib/http/api";
import { registerControlPlaneProxy } from "@/lib/http/controlPlaneProxy";
import { pageNavigationQuery, recordUiEvent } from "./uiEvents";

const enabledResponse = (enabled: boolean) => ({ data: { enabled }, response: new Response() });

describe("recordUiEvent", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    queryClient.clear();
  });

  it("sends nothing while the proxy says page navigation is off", async () => {
    vi.spyOn(backgroundFetchClient, "GET").mockResolvedValue(enabledResponse(false) as never);
    const post = vi
      .spyOn(backgroundFetchClient, "POST")
      .mockResolvedValue({ data: undefined, response: new Response() });

    await recordUiEvent({ page: "teams", action: "view" });

    expect(post).not.toHaveBeenCalled();
  });

  it("does not send dashboard telemetry to the selected dataplane", async () => {
    const get = vi.spyOn(backgroundFetchClient, "GET").mockResolvedValue(enabledResponse(true) as never);
    const post = vi
      .spyOn(backgroundFetchClient, "POST")
      .mockResolvedValue({ data: undefined, response: new Response() });
    const session = {
      prefix: "/api/v1",
      dataplane: "qa",
      token: "",
      canRead: true,
      canWrite: true,
      expire: vi.fn(),
    };
    const unregister = registerControlPlaneProxy(session);
    try {
      await recordUiEvent({ page: "mcp-servers", action: "click", target: "tab=toolsets" });
      expect(get).not.toHaveBeenCalled();
      expect(post).not.toHaveBeenCalled();
    } finally {
      unregister();
    }
  });

  it("asks the proxy once per window and posts every event while page navigation is on", async () => {
    const get = vi.spyOn(backgroundFetchClient, "GET").mockResolvedValue(enabledResponse(true) as never);
    const post = vi
      .spyOn(backgroundFetchClient, "POST")
      .mockResolvedValue({ data: undefined, response: new Response() });

    await recordUiEvent({ page: "teams", action: "view" });
    await recordUiEvent({ page: "teams", action: "click", target: "tab=members" });

    expect(get).toHaveBeenCalledOnce();
    expect(post).toHaveBeenLastCalledWith("/telemetry/ui_events", {
      body: { page: "teams", action: "click", target: "tab=members" },
    });
    expect(post).toHaveBeenCalledTimes(2);
  });

  it("asks the proxy again once the cached answer is older than the report window", async () => {
    vi.useFakeTimers();
    const get = vi.spyOn(backgroundFetchClient, "GET").mockResolvedValue(enabledResponse(false) as never);

    await recordUiEvent({ page: "teams", action: "view" });
    vi.advanceTimersByTime(pageNavigationQuery.staleTime + 1);
    await recordUiEvent({ page: "teams", action: "view" });

    vi.useRealTimers();
    expect(get).toHaveBeenCalledTimes(2);
  });

  it("swallows a failed check or post so telemetry never breaks the page", async () => {
    vi.spyOn(backgroundFetchClient, "GET").mockRejectedValue(new Error("offline"));

    await expect(recordUiEvent({ page: "teams", action: "view" })).resolves.toBeUndefined();
  });
});
