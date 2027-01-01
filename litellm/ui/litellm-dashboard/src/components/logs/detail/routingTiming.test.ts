import { describe, expect, it } from "vitest";
import { AUTOROUTER_CLASSIFIER_ORIGIN } from "./ClassifyTag";
import {
  findSiblingClassifierLog,
  formatRoutingDuration,
  isDecisionModelRouting,
  resolveRoutingTiming,
} from "./routingTiming";

describe("routingTiming", () => {
  it("combines recorded classifier latency with downstream model duration", () => {
    const timing = resolveRoutingTiming({
      decision: {
        cause: "jev_classifier",
        classifier_model: "nimble-classifier",
        classifier_latency_ms: 3080,
      },
      modelDurationMs: 4120,
    });

    expect(timing.classifierLatencyMs).toBe(3080);
    expect(timing.modelDurationMs).toBe(4120);
    expect(timing.totalDurationMs).toBe(7200);
    expect(Math.round(timing.routingSharePct)).toBe(43);
    expect(Math.round(timing.modelSharePct)).toBe(57);
  });

  it("falls back to sibling classifier duration only for decision-model routes", () => {
    const decisionRoute = resolveRoutingTiming({
      decision: { cause: "llm_classifier", classifier_model: "nimble-classifier" },
      modelDurationMs: 4120,
      fallbackClassifierDurationMs: 3080,
    });
    expect(decisionRoute.totalDurationMs).toBe(7200);

    const heuristicRoute = resolveRoutingTiming({
      decision: { cause: "heuristic_scorer", score: 0.25 },
      modelDurationMs: 4120,
      fallbackClassifierDurationMs: 3080,
    });
    expect(heuristicRoute.classifierLatencyMs).toBeNull();
    expect(heuristicRoute.totalDurationMs).toBeNull();
  });

  it("identifies decision-model routes from cause or classifier telemetry", () => {
    expect(isDecisionModelRouting({ cause: "jev_classifier" })).toBe(true);
    expect(isDecisionModelRouting({ cause: "llm_classifier" })).toBe(true);
    expect(isDecisionModelRouting({ cause: "heuristic_scorer", classifier_latency_ms: 120 })).toBe(true);
    expect(isDecisionModelRouting({ cause: "heuristic_scorer", score: 0.2 })).toBe(false);
    expect(isDecisionModelRouting(null)).toBe(false);
  });

  it("matches the sibling classifier log by timestamp in multi-turn sessions", () => {
    const sessionLogs = [
      {
        request_id: "cls-1",
        model: "nimble-classifier",
        startTime: "2026-12-10T15:25:00.000Z",
        endTime: "2026-12-10T15:25:01.000Z",
        request_duration_ms: 1000,
        metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
      },
      {
        request_id: "req-1",
        model: "claude-haiku-5",
        startTime: "2026-12-10T15:25:01.050Z",
        endTime: "2026-12-10T15:25:03.050Z",
        request_duration_ms: 2000,
      },
      {
        request_id: "cls-2",
        model: "nimble-classifier",
        startTime: "2026-12-10T15:25:20.000Z",
        endTime: "2026-12-10T15:25:23.080Z",
        request_duration_ms: 3080,
        metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
      },
      {
        request_id: "req-2",
        model: "claude-haiku-5",
        startTime: "2026-12-10T15:25:23.120Z",
        endTime: "2026-12-10T15:25:27.240Z",
        request_duration_ms: 4120,
      },
    ];

    expect(findSiblingClassifierLog(sessionLogs[3], sessionLogs)).toEqual({
      durationMs: 3080,
      model: "nimble-classifier",
    });
    expect(findSiblingClassifierLog(sessionLogs[2], sessionLogs)).toBeUndefined();
  });

  it("formats sub-second durations in ms and >=1s durations in seconds", () => {
    expect(formatRoutingDuration(283.4)).toBe("283 ms");
    expect(formatRoutingDuration(3080)).toBe("3.08 s");
    expect(formatRoutingDuration(7200)).toBe("7.20 s");
    expect(formatRoutingDuration(-1)).toBe("-");
  });
});
