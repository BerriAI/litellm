// @vitest-environment jsdom
import { act, renderHook, waitFor } from "@testing-library/react";
import { withNuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import { describe, expect, it, vi } from "vitest";

import { logFilterParsers, logsSessionsHref, parseAsIsoTimestamp, useLogFilterUrlState } from "./logFilterRouting";
import { LOG_FILTER_IDS } from "./useLogFilterLogic";

describe("logFilterRouting", () => {
  describe("logsSessionsHref", () => {
    it("encodes user_id, start_time, end_time, and optional status", () => {
      const params = {
        userId: "user/alice+1@example.com",
        startTime: "2026-12-20T00:00:00Z",
        endTime: "2026-12-21T00:00:00Z",
        status: "failure" as const,
      };
      expect(logsSessionsHref(params)).toBe(
        "/ui/logs?user_id=user%2Falice%2B1%40example.com&start_time=2026-12-20T00%3A00%3A00Z&end_time=2026-12-21T00%3A00%3A00Z&status=failure",
      );
    });

    it("omits status when undefined", () => {
      expect(
        logsSessionsHref({
          userId: "user-1",
          startTime: "2026-12-20T00:00:00Z",
          endTime: "2026-12-21T00:00:00Z",
        }),
      ).toBe("/ui/logs?user_id=user-1&start_time=2026-12-20T00%3A00%3A00Z&end_time=2026-12-21T00%3A00%3A00Z");
    });
  });

  describe("parseAsIsoTimestamp", () => {
    it.each(["2026-12-20T00:00:00Z", "2026-12-20T00:00:00.123Z", "2026-12-20T05:30:00+05:30", "2026-12-20T00:00Z"])(
      "accepts valid ISO-8601 instant %s",
      (value) => {
        expect(parseAsIsoTimestamp.parse(value)).toBe(value);
      },
    );

    it.each(["2026-12-20", "not-a-date", "2026-12-20T00:00:00", "2026-99-99T00:00:00Z", ""])(
      "rejects non-instant or invalid timestamp %s",
      (value) => {
        expect(parseAsIsoTimestamp.parse(value)).toBeNull();
      },
    );
  });

  describe("logFilterParsers.status", () => {
    it("accepts only success and failure", () => {
      expect(logFilterParsers.status.parse("failure")).toBe("failure");
      expect(logFilterParsers.status.parse("success")).toBe("success");
      expect(logFilterParsers.status.parse("error")).toBeNull();
    });
  });

  describe("useLogFilterUrlState", () => {
    it("keeps a clean logs URL untouched for local filter edits", () => {
      const onUrlUpdate = vi.fn<(event: UrlUpdateEvent) => void>();
      const wrapper = withNuqsTestingAdapter({ searchParams: "", onUrlUpdate });
      const { result } = renderHook(() => useLogFilterUrlState(), { wrapper });

      act(() => {
        result.current.syncUrlFilters([
          { id: LOG_FILTER_IDS.USER_ID, value: "user-alice" },
          { id: LOG_FILTER_IDS.STATUS, value: "failure" },
        ]);
      });
      expect(onUrlUpdate).not.toHaveBeenCalled();
    });

    it("syncs adding, clearing, and re-adding user_id and status filters within a linked URL window", async () => {
      const onUrlUpdate = vi.fn<(event: UrlUpdateEvent) => void>();
      const wrapper = withNuqsTestingAdapter({
        searchParams: "?start_time=2026-12-20T00%3A00%3A00Z&end_time=2026-12-20T23%3A59%3A59.999Z",
        onUrlUpdate,
      });
      const { result } = renderHook(() => useLogFilterUrlState(), { wrapper });

      act(() => {
        result.current.syncUrlFilters([{ id: LOG_FILTER_IDS.MODEL_ID, value: "gpt-4o" }]);
      });
      expect(onUrlUpdate).not.toHaveBeenCalled();

      act(() => {
        result.current.syncUrlFilters([
          { id: LOG_FILTER_IDS.USER_ID, value: "user-alice" },
          { id: LOG_FILTER_IDS.STATUS, value: "failure" },
        ]);
      });
      await waitFor(() => {
        expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("user_id")).toBe("user-alice");
      });
      expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("status")).toBe("failure");

      act(() => {
        result.current.syncUrlFilters([]);
      });
      await waitFor(() => {
        expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("user_id")).toBeNull();
      });
      expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("status")).toBeNull();

      act(() => {
        result.current.syncUrlFilters([{ id: LOG_FILTER_IDS.USER_ID, value: "user-bob" }]);
      });
      await waitFor(() => {
        expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("user_id")).toBe("user-bob");
      });
      expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("status")).toBeNull();
    });
  });
});
