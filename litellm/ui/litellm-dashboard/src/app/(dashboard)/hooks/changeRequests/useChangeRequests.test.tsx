import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { jsonResponse } from "../../../../../tests/test-utils";
import { getAgentInfo, proposeAgentChangeCall } from "@/components/networking";
import { useChangeRequests } from "./useChangeRequests";

const PROPOSAL = {
  id: "cr-1",
  resource_type: "agent",
  resource_id: "agent-1",
  made_from: 1,
  is_create: false,
  out_of_date: false,
  status: "proposed",
  version: null,
  config: { agent_name: "billing-bot" },
  team_id: "team-1",
  created_by: "alice",
  decided_by: null,
  note: null,
  created_at: "2026-12-01T10:00:00Z",
  decided_at: null,
};

describe("useChangeRequests over HTTP", () => {
  const fetchMock = vi.fn();
  let client: QueryClient;

  const setup = (accessToken: string | null, enabled = true) => {
    client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    );
    return renderHook((active) => useChangeRequests(accessToken, active, "proposed"), {
      wrapper,
      initialProps: enabled,
    });
  };
  const settled = () => waitFor(() => expect(client.isFetching()).toBe(0));

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it("returns the proposals the proxy lists, asking for the status with the caller's token", async () => {
    fetchMock.mockResolvedValue(jsonResponse([PROPOSAL]));

    const { result } = setup("tok");

    await waitFor(() => expect(result.current.proposals).toEqual([PROPOSAL]));
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toContain("/v1/change_requests?status=proposed");
    expect(init.headers).toMatchObject({ Authorization: "Bearer tok" });
  });

  it.each([0, 5])("loads the agent and its version %i from the same response", async (version) => {
    const response = jsonResponse({ agent_id: "agent-1", agent_name: "billing", agent_card_params: {} });
    response.headers.set("x-litellm-agent-version", String(version));
    fetchMock.mockResolvedValue(response);
    expect(await getAgentInfo("tok", "agent-1")).toMatchObject({ agent_name: "billing", resourceVersion: version });
  });

  it.each([0, 5])("submits the version used to seed a revision from v%s", async (expectedVersion) => {
    fetchMock.mockResolvedValue(jsonResponse(PROPOSAL));
    const revision = {
      resourceId: PROPOSAL.resource_id,
      teamId: PROPOSAL.team_id,
      change: { litellm_params_patch: { cost_per_query: null } },
      expectedVersion,
    };
    await proposeAgentChangeCall("tok", revision);
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toMatchObject({ expected_version: expectedVersion });
  });

  it("stays null when the proxy answers 404 because change requests are switched off", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ detail: "Not Found" }, 404));

    const { result } = setup("tok");

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    await settled();
    expect(result.current.proposals).toBeNull();
    expect(result.current.failed).toBe(false);
  });

  it("distinguishes a failed read from a disabled feature", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ detail: "boom" }, 500));

    const { result } = setup("tok");

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    await settled();
    expect(result.current.proposals).toBeNull();
    expect(result.current.failed).toBe(true);
  });

  it("goes back to null when a reload fails after a successful load", async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse([PROPOSAL])).mockResolvedValueOnce(jsonResponse({}, 500));

    const { result } = setup("tok");
    await waitFor(() => expect(result.current.proposals).toEqual([PROPOSAL]));

    act(() => result.current.reload());

    await waitFor(() => expect(result.current.proposals).toBeNull());
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("stops showing cached proposals and reloading when the role loses access", async () => {
    fetchMock.mockResolvedValue(jsonResponse([PROPOSAL]));
    const { result, rerender } = setup("tok");
    await waitFor(() => expect(result.current.proposals).toEqual([PROPOSAL]));

    rerender(false);
    act(() => result.current.reload());

    expect(result.current.proposals).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("does not call the proxy without a token or when it is not enabled", () => {
    setup(null);
    setup("tok", false);

    expect(fetchMock).not.toHaveBeenCalled();
  });
});
