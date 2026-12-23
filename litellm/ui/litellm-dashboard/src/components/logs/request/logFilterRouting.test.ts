import { describe, expect, it } from "vitest";

import { logFilterParsers, logsSessionsHref, parseAsIsoTimestamp } from "./logFilterRouting";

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
});
