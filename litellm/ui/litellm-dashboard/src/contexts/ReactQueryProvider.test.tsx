import { QueryClient } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import { ApiError } from "@/lib/http/client";
import { shouldRetry } from "./ReactQueryProvider";

const attempts = async (error: Error) => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: shouldRetry, retryDelay: 0 } } });
  const queryFn = vi.fn().mockRejectedValue(error);
  await expect(client.fetchQuery({ queryKey: ["q"], queryFn })).rejects.toBe(error);
  return queryFn.mock.calls.length;
};

describe("root query retry policy", () => {
  it("does not retry client errors", async () => {
    expect(await attempts(new ApiError("missing", 404, null))).toBe(1);
    expect(await attempts(new ApiError("forbidden", 403, null))).toBe(1);
  });

  it("does not retry a malformed success response, which a retry cannot fix", async () => {
    expect(await attempts(new ApiError("Expected JSON from /lens but the server returned text/html", 200, ""))).toBe(1);
  });

  it("retries server and network errors", async () => {
    expect(await attempts(new ApiError("down", 503, null))).toBe(4);
    expect(await attempts(new TypeError("Failed to fetch"))).toBe(4);
  });

  it("retries a bad gateway", async () => {
    expect(await attempts(new ApiError("bad gateway", 502, null))).toBe(4);
  });

  it("does not retry a database read the proxy cancelled at its time limit, which a retry would only run again", async () => {
    const readTimeout = new Headers({ "x-litellm-db-read-timeout": "30" });
    expect(await attempts(new ApiError("Spend per user took longer than 30s", 503, null, readTimeout))).toBe(1);
  });
});
