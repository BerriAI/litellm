import { describe, expect, it } from "vitest";
import { AUTOROUTER_CLASSIFIER_ORIGIN } from "./ClassifyTag";
import {
  findSiblingClassifierDurationMs,
  formatRoutingDuration,
  isStreamingLogEntry,
  partitionRoutingSignals,
  resolveRoutingTiming,
  sortClassifierProbabilities,
} from "./routingTiming";

describe("isStreamingLogEntry", () => {
  it("detects streaming requests from proxy_server_request or distinct completionStartTime", () => {
    expect(isStreamingLogEntry({ proxy_server_request: { stream: true } })).toBe(true);
    expect(isStreamingLogEntry({ proxy_server_request: '{"stream":true}' })).toBe(true);
    expect(isStreamingLogEntry({ proxy_server_request: { stream: false } })).toBe(false);
    expect(
      isStreamingLogEntry({
        completionStartTime: "2026-12-10T14:26:52.000Z",
        endTime: "2026-12-10T14:26:57.000Z",
      }),
    ).toBe(true);
    expect(
      isStreamingLogEntry({
        completionStartTime: "2026-12-10T14:26:57.000Z",
        endTime: "2026-12-10T14:26:57.000Z",
      }),
    ).toBe(false);
  });
});

describe("resolveRoutingTiming", () => {
  it("computes total duration and shares when classifier latency and model duration are both present", () => {
    const timing = resolveRoutingTiming({
      decision: { cause: "jev_classifier", classifier_latency_ms: 283 },
      modelDurationMs: 5961,
    });

    expect(timing.classifierLatencyMs).toBe(283);
    expect(timing.modelDurationMs).toBe(5961);
    expect(timing.totalDurationMs).toBe(6244);
    expect(timing.routingSharePct).toBeCloseTo((283 / 6244) * 100, 3);
    expect(timing.modelSharePct).toBeCloseTo((5961 / 6244) * 100, 3);
  });

  it("derives model-only duration without double-counting when request duration already includes classification", () => {
    const timing = resolveRoutingTiming({
      decision: { cause: "jev_classifier", classifier_latency_ms: 283 },
      modelDurationMs: 6244,
      durationIncludesClassifier: true,
    });

    expect(timing.classifierLatencyMs).toBe(283);
    expect(timing.modelDurationMs).toBe(5961);
    expect(timing.totalDurationMs).toBe(6244);
    expect(timing.routingSharePct).toBeCloseTo((283 / 6244) * 100, 3);
    expect(timing.modelSharePct).toBeCloseTo((5961 / 6244) * 100, 3);
  });

  it("uses sibling classifier fallback duration on legacy decision-model logs without classifier_latency_ms", () => {
    const timing = resolveRoutingTiming({
      decision: { cause: "jev_classifier", classifier_model: "laya/typed-decisions" },
      modelDurationMs: 5961,
      fallbackClassifierDurationMs: 283,
    });

    expect(timing.classifierLatencyMs).toBe(283);
    expect(timing.totalDurationMs).toBe(6244);
  });

  it("ignores fallback classifier duration for local heuristic routes", () => {
    const timing = resolveRoutingTiming({
      decision: { cause: "heuristic_scorer", score: 0.42 },
      modelDurationMs: 1200,
      fallbackClassifierDurationMs: 283,
    });

    expect(timing.classifierLatencyMs).toBeNull();
    expect(timing.totalDurationMs).toBeNull();
  });

  it("returns classifier latency without inventing a total when no downstream model ran", () => {
    const timing = resolveRoutingTiming({
      decision: { cause: "jev_classifier", classifier_latency_ms: 145 },
      modelDurationMs: undefined,
    });

    expect(timing.classifierLatencyMs).toBe(145);
    expect(timing.modelDurationMs).toBeNull();
    expect(timing.totalDurationMs).toBeNull();
  });
});

describe("findSiblingClassifierDurationMs", () => {
  it("resolves the unique classifier call in a two-call session", () => {
    const main = {
      request_id: "req-main",
      startTime: "2026-12-10T14:26:51.300Z",
      endTime: "2026-12-10T14:26:57.261Z",
      request_duration_ms: 5961,
      metadata: {},
    };
    const classifier = {
      request_id: "req-clf",
      startTime: "2026-12-10T14:26:51.000Z",
      endTime: "2026-12-10T14:26:51.283Z",
      request_duration_ms: 283,
      metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
    };

    expect(findSiblingClassifierDurationMs(main, [main, classifier])).toBe(283);
    expect(findSiblingClassifierDurationMs(classifier, [main, classifier])).toBeUndefined();
  });

  it("enforces timing guards even when a session has only one classifier and one request", () => {
    const main = {
      request_id: "req-main",
      startTime: "2026-12-10T14:26:51.300Z",
      endTime: "2026-12-10T14:26:57.261Z",
      request_duration_ms: 5961,
      metadata: {},
    };
    const laterClassifier = {
      request_id: "req-clf-later",
      startTime: "2026-12-10T14:26:52.000Z",
      endTime: "2026-12-10T14:26:52.283Z",
      request_duration_ms: 283,
      metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
    };
    const staleClassifier = {
      request_id: "req-clf-stale",
      startTime: "2026-12-10T14:25:00.000Z",
      endTime: "2026-12-10T14:25:00.283Z",
      request_duration_ms: 283,
      metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
    };

    expect(findSiblingClassifierDurationMs(main, [main, laterClassifier])).toBeUndefined();
    expect(findSiblingClassifierDurationMs(main, [main, staleClassifier])).toBeUndefined();
  });

  it("picks the closest preceding classifier call in a multi-turn session", () => {
    const clf1 = {
      request_id: "clf-1",
      startTime: "2026-12-10T14:26:00.000Z",
      endTime: "2026-12-10T14:26:00.200Z",
      request_duration_ms: 200,
      metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
    };
    const req1 = {
      request_id: "req-1",
      startTime: "2026-12-10T14:26:00.220Z",
      endTime: "2026-12-10T14:26:02.000Z",
      request_duration_ms: 1780,
      metadata: {},
    };
    const clf2 = {
      request_id: "clf-2",
      startTime: "2026-12-10T14:26:10.000Z",
      endTime: "2026-12-10T14:26:10.310Z",
      request_duration_ms: 310,
      metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
    };
    const req2 = {
      request_id: "req-2",
      startTime: "2026-12-10T14:26:10.330Z",
      endTime: "2026-12-10T14:26:15.000Z",
      request_duration_ms: 4670,
      metadata: {},
    };

    expect(findSiblingClassifierDurationMs(req2, [clf1, req1, clf2, req2])).toBe(310);
  });

  it("omits ambiguous sibling matches when concurrent requests overlap in the same session", () => {
    const clf1 = {
      request_id: "clf-1",
      startTime: "2026-12-10T14:26:00.000Z",
      endTime: "2026-12-10T14:26:00.200Z",
      request_duration_ms: 200,
      metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
    };
    const req1 = {
      request_id: "req-1",
      startTime: "2026-12-10T14:26:00.220Z",
      endTime: "2026-12-10T14:26:05.000Z",
      request_duration_ms: 4780,
      metadata: {},
    };
    const clf2 = {
      request_id: "clf-2",
      startTime: "2026-12-10T14:26:00.050Z",
      endTime: "2026-12-10T14:26:00.230Z",
      request_duration_ms: 180,
      metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
    };
    const req2 = {
      request_id: "req-2",
      startTime: "2026-12-10T14:26:00.240Z",
      endTime: "2026-12-10T14:26:04.000Z",
      request_duration_ms: 3760,
      metadata: {},
    };

    expect(findSiblingClassifierDurationMs(req1, [clf1, req1, clf2, req2])).toBeUndefined();
    expect(findSiblingClassifierDurationMs(req2, [clf1, req1, clf2, req2])).toBeUndefined();
  });

  it("never borrows a classifier that ended after the non-streaming request started", () => {
    const ownClf = {
      request_id: "clf-own",
      startTime: "2026-12-10T14:26:00.000Z",
      endTime: "2026-12-10T14:26:00.200Z",
      request_duration_ms: 200,
      metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
    };
    const req1 = {
      request_id: "req-1",
      startTime: "2026-12-10T14:26:00.220Z",
      endTime: "2026-12-10T14:26:02.000Z",
      request_duration_ms: 1780,
      metadata: {},
    };
    const otherClf = {
      request_id: "clf-other",
      startTime: "2026-12-10T14:26:00.050Z",
      endTime: "2026-12-10T14:26:00.230Z",
      request_duration_ms: 180,
      metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
    };

    expect(findSiblingClassifierDurationMs(req1, [ownClf, req1, otherClf])).toBe(200);
  });

  it("matches a contained classifier for a legacy streaming request in a sequential session", () => {
    const req1 = {
      request_id: "req-stream-1",
      startTime: "2026-12-10T14:26:00.000Z",
      endTime: "2026-12-10T14:26:03.000Z",
      proxy_server_request: { stream: true },
      request_duration_ms: 3000,
      metadata: {},
    };
    const clf1 = {
      request_id: "clf-1",
      startTime: "2026-12-10T14:26:00.010Z",
      endTime: "2026-12-10T14:26:00.250Z",
      request_duration_ms: 240,
      metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
    };
    const req2 = {
      request_id: "req-stream-2",
      startTime: "2026-12-10T14:26:10.000Z",
      endTime: "2026-12-10T14:26:15.000Z",
      proxy_server_request: { stream: true },
      request_duration_ms: 5000,
      metadata: {},
    };
    const clf2 = {
      request_id: "clf-2",
      startTime: "2026-12-10T14:26:10.020Z",
      endTime: "2026-12-10T14:26:10.330Z",
      request_duration_ms: 310,
      metadata: { internal_call_origin: AUTOROUTER_CLASSIFIER_ORIGIN },
    };

    expect(findSiblingClassifierDurationMs(req2, [req1, clf1, req2, clf2])).toBe(310);
  });
});

describe("formatRoutingDuration", () => {
  it("formats sub-second values in ms and second-scale values in seconds", () => {
    expect(formatRoutingDuration(283.4)).toBe("283 ms");
    expect(formatRoutingDuration(999)).toBe("999 ms");
    expect(formatRoutingDuration(1000)).toBe("1.00 s");
    expect(formatRoutingDuration(6244)).toBe("6.24 s");
  });
});

describe("sortClassifierProbabilities", () => {
  it("orders canonical tiers from SIMPLE to REASONING", () => {
    const probabilities = {
      MEDIUM: 0.228,
      SIMPLE: 0.151,
      COMPLEX: 0.282,
      REASONING: 0.339,
    };
    expect(sortClassifierProbabilities(probabilities).map(([tier]) => tier)).toEqual([
      "SIMPLE",
      "MEDIUM",
      "COMPLEX",
      "REASONING",
    ]);
  });

  it("orders custom tiers descending by probability", () => {
    expect(
      sortClassifierProbabilities({
        BILLING: 0.12,
        SECURITY: 0.71,
        GENERAL: 0.17,
      }).map(([tier]) => tier),
    ).toEqual(["SECURITY", "GENERAL", "BILLING"]);
  });
});

describe("partitionRoutingSignals", () => {
  it("separates redundant classifier telemetry when structured probabilities are shown", () => {
    const result = partitionRoutingSignals(
      ["laya-classifier:REASONING", "laya-confidence=0.029000", "tier-probability:COMPLEX=0.282100", "modality:image"],
      {
        cause: "jev_classifier",
        classifier_probabilities: { COMPLEX: 0.2821, REASONING: 0.3392 },
        classifier_confidence: 0.029,
      },
    );

    expect(result.primary).toEqual(["modality:image"]);
    expect(result.raw).toEqual([
      "laya-classifier:REASONING",
      "laya-confidence=0.029000",
      "tier-probability:COMPLEX=0.282100",
    ]);
  });

  it("keeps all signals primary on legacy rows without structured classifier fields", () => {
    const signals = ["request-type:code_generation", "tier-probability:simple=0.100000"];
    const result = partitionRoutingSignals(signals, { cause: "heuristic_v2" });

    expect(result.primary).toEqual(signals);
    expect(result.raw).toEqual([]);
  });
});
