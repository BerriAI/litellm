import { renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useGuardrailList } from "./useGuardrailList";

describe("useGuardrailList", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("lists the guardrails that run for the person", async () => {
    const fetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({ guardrails: [{ guardrail_name: "mine" }] })));
    vi.stubGlobal("fetch", fetch);

    const { result } = renderHook(() => useGuardrailList("token"));

    await waitFor(() => expect(result.current.names).toEqual(["mine"]));
    expect(fetch).toHaveBeenCalledExactlyOnceWith("/v2/guardrails/list?usable_only=true", expect.anything());
  });
});
