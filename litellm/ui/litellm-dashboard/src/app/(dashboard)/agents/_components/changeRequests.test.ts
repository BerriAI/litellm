import { describe, expect, it } from "vitest";
import { ApiError } from "@/lib/http/client";
import { readFailure } from "./changeRequests";

describe("readFailure", () => {
  const answered = (status: number, body: unknown) => new ApiError("boom", status, body);

  it.each([
    ["no answer at all", new TypeError("Failed to fetch"), "unanswered", true],
    ["a gateway error", answered(502, "<html>"), "unanswered", true],
    ["a lost database", answered(503, { detail: { code: "store_unavailable" } }), "store_unavailable", true],
    ["a hidden change", answered(404, { detail: "Not Found" }), "not_found", false],
    ["an ended session", answered(401, { error: { message: "expired" } }), "signed_out", false],
    ["a refusal from elsewhere", answered(403, { error: { message: "no" } }), "forbidden", false],
    ["an unknown refusal", answered(422, { detail: "odd" }), "failed", false],
    ["a moved agent", answered(409, { detail: { code: "stale_version" } }), "stale_version", true],
    ["a busy agent", answered(409, { detail: { code: "retry_transaction" } }), "retry_transaction", false],
  ])("reads %s", (_, error, code, reloadFirst) => {
    expect(readFailure(error)).toMatchObject({ code, reloadFirst });
  });
});
