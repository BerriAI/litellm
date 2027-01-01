import { describe, expect, it } from "vitest";
import { getOutputTokensPerSecond, sortSessionLogs } from "./utils";

const log = (id: string, startTime: string, endTime: string, request_duration_ms?: number) => ({
  request_id: id,
  startTime,
  endTime,
  request_duration_ms,
});

const ids = (rows: { request_id: string }[]) => rows.map((row) => row.request_id);

describe("sortSessionLogs", () => {
  const rows = [
    log("mid-duration", "2026-07-08T10:00:01.000Z", "2026-07-08T10:00:01.500Z", 2000),
    log("longest", "2026-07-08T10:00:02.000Z", "2026-07-08T10:00:02.500Z", 5000),
    log("shortest", "2026-07-08T10:00:03.000Z", "2026-07-08T10:00:03.500Z", 300),
    log("earliest-no-duration-field", "2026-07-08T10:00:00.000Z", "2026-07-08T10:00:04.000Z"),
  ];

  it("duration mode sorts longest call first, deriving duration from timestamps when the field is missing", () => {
    expect(ids(sortSessionLogs(rows, "duration"))).toEqual([
      "longest",
      "earliest-no-duration-field",
      "mid-duration",
      "shortest",
    ]);
  });

  it("start_time mode sorts calls in the order they started", () => {
    expect(ids(sortSessionLogs(rows, "start_time"))).toEqual([
      "earliest-no-duration-field",
      "mid-duration",
      "longest",
      "shortest",
    ]);
  });

  it("does not mutate the input array", () => {
    const input = [...rows];
    sortSessionLogs(input, "duration");
    expect(ids(input)).toEqual(ids(rows));
  });
});

describe("getOutputTokensPerSecond", () => {
  const row = {
    call_type: "acompletion",
    completion_tokens: 100,
    request_duration_ms: 3000,
    cache_hit: "False",
    metadata: { status: "success" },
  };

  it.each([
    "completion",
    "acompletion",
    "text_completion",
    "atext_completion",
    "responses",
    "aresponses",
    "anthropic_messages",
    "aanthropic_messages",
    "generate_content",
    "agenerate_content",
    "generate_content_stream",
    "agenerate_content_stream",
  ])("divides output tokens by request seconds for %s", (call_type) => {
    expect(getOutputTokensPerSecond({ ...row, call_type })).toBeCloseTo(33.333333, 5);
  });

  it.each(["None", "", "False"])("treats cache_hit %j as served by the provider", (cache_hit) => {
    expect(getOutputTokensPerSecond({ ...row, cache_hit })).toBeCloseTo(33.333333, 5);
  });

  it.each([
    ["a cache hit", { cache_hit: "True" }],
    ["a failed request", { metadata: { status: "failure" } }],
    ["a failure on the log row", { status: "failure" }],
    ["non-finite output tokens", { completion_tokens: Infinity }],
    ["non-finite duration", { request_duration_ms: Infinity }],
    ["negative output tokens", { completion_tokens: -1 }],
    ["no output tokens", { completion_tokens: 0 }],
    ["missing output tokens", { completion_tokens: undefined as unknown as number }],
    ["a missing duration", { request_duration_ms: undefined }],
    ["a zero duration", { request_duration_ms: 0 }],
    ["a negative duration", { request_duration_ms: -5 }],
    ["an embedding", { call_type: "aembedding" }],
    ["image generation", { call_type: "aimage_generation" }],
    ["transcription", { call_type: "atranscription" }],
    ["a realtime session", { call_type: "_arealtime" }],
    ["a pass-through request", { call_type: "pass_through_endpoint" }],
    ["a batch cost row", { call_type: "aretrieve_batch" }],
  ])("has no value for %s", (_, overrides) => {
    expect(getOutputTokensPerSecond({ ...row, ...overrides })).toBeUndefined();
  });
});
