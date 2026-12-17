import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Agent, AgentsResponse } from "@/components/agents/types";
import { getAgentsList } from "@/components/networking";
import { useAgentList } from "./useAgentList";

vi.mock("@/components/networking", () => ({ getAgentsList: vi.fn() }));

const load = vi.mocked(getAgentsList);
function page(version: number): AgentsResponse {
  const agent: Agent = {
    agent_id: "catalog",
    agent_name: "Catalog",
    agent_card_params: {},
    litellm_params: {},
    version,
    enabled: true,
    identity_managed: false,
    jwt_auth_configured: false,
    execution_mode: "both",
    object_permission: null,
  };
  return { agents: [agent] };
}

const settle = async (delay = 0) => {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(delay);
  });
};

beforeEach(() => {
  vi.useFakeTimers();
  load.mockReset();
});
afterEach(() => {
  vi.useRealTimers();
});

it("ignores a delayed list and an old write callback after the account changes", async () => {
  const previous = Promise.withResolvers<AgentsResponse>();
  const current = Promise.withResolvers<AgentsResponse>();
  load.mockReturnValueOnce(previous.promise).mockReturnValueOnce(current.promise);
  const { result, rerender } = renderHook(useAgentList, { initialProps: "first" });
  const oldRefresh = result.current.refresh;
  rerender("second");
  act(() => oldRefresh({ id: "catalog", version: 5 }));
  current.resolve(page(1));
  await settle();
  previous.resolve(page(4));
  await settle();
  expect(result.current.rows).toEqual(page(1).agents);
  expect(result.current.initial).toBe(false);
  expect(load).toHaveBeenCalledTimes(2);
});

it("does not replace a filtered list with a late unfiltered response", async () => {
  const original = Promise.withResolvers<AgentsResponse>();
  load.mockReturnValueOnce(original.promise).mockResolvedValueOnce({ agents: [] });
  const { result } = renderHook(() => useAgentList("first"));
  act(() => result.current.refresh(undefined, true));
  await settle();
  original.resolve(page(3));
  await settle();
  expect(load).toHaveBeenLastCalledWith("first", true);
  expect(result.current.health).toBe(true);
  expect(result.current.rows).toEqual([]);
});

it("never resurrects a deleted row during retry, and stops after the final failure", async () => {
  load.mockResolvedValue(page(3));
  const { result } = renderHook(() => useAgentList("first"));
  await settle();
  expect(result.current.rows).toEqual(page(3).agents);
  act(() => result.current.refresh({ id: "catalog", version: null }));
  await settle(20000);
  expect(result.current.rows).toEqual([]);
  expect(result.current.failed).toBe(true);
  expect(result.current.refreshing).toBe(false);
  expect(load).toHaveBeenCalledTimes(6);
  load.mockResolvedValueOnce({ agents: [] });
  act(() => result.current.refresh());
  await settle();
  expect(result.current.failed).toBe(false);
  expect(result.current.rows).toEqual([]);
});

it("waits for the committed version but allows a later deletion by another admin", async () => {
  load.mockResolvedValueOnce(page(3)).mockResolvedValueOnce(page(3)).mockResolvedValueOnce(page(4));
  const { result } = renderHook(() => useAgentList("first"));
  await settle();
  act(() => result.current.refresh({ id: "catalog", version: 4 }));
  await settle();
  expect(result.current.rows).toEqual([]);
  await settle(500);
  expect(result.current.rows).toEqual(page(4).agents);
  load.mockResolvedValueOnce({ agents: [] });
  act(() => result.current.refresh());
  await settle();
  expect(result.current.rows).toEqual([]);
  expect(result.current.refreshing).toBe(false);
});
