import http from 'k6/http';
import exec from 'k6/execution';
import { check } from 'k6';
import { Counter, Rate, Trend } from 'k6/metrics';

const GATEWAY_URL = __ENV.GATEWAY_URL;
const API_KEYS = (__ENV.HOT_API_KEYS || '').split(',').filter((key) => key !== '');
const MODEL = __ENV.MODEL || 'bench';
const RATE = Number(__ENV.RATE || 150);
const WARMUP = __ENV.WARMUP || '120s';
const DURATION = __ENV.DURATION || '600s';
const PRE_ALLOCATED_VUS = Number(__ENV.PRE_ALLOCATED_VUS || 200);
const MAX_VUS = Number(__ENV.MAX_VUS || 2000);
const SUMMARY_OUT = __ENV.SUMMARY_OUT || 'g3-summary.json';

if (!GATEWAY_URL || API_KEYS.length === 0) {
  throw new Error('GATEWAY_URL and HOT_API_KEYS (comma-separated keys of the hot organization) are required');
}

const arrival = (startTime, duration) => ({
  executor: 'constant-arrival-rate',
  rate: RATE,
  timeUnit: '1s',
  duration,
  startTime,
  preAllocatedVUs: PRE_ALLOCATED_VUS,
  maxVUs: MAX_VUS,
});

export const options = {
  scenarios: {
    warmup: arrival('0s', WARMUP),
    sample: arrival(WARMUP, DURATION),
  },
  summaryTrendStats: ['min', 'med', 'p(90)', 'p(99)', 'max', 'count'],
  thresholds: {
    'bench_errors{scenario:sample}': ['rate<=0.0001'],
    'dropped_iterations{scenario:sample}': ['count==0'],
    'iterations{scenario:sample}': [`rate>=${RATE * 0.99}`],
  },
};

http.setResponseCallback(http.expectedStatuses(200));

const benchErrors = new Rate('bench_errors');
const missingUpstreamUs = new Counter('missing_upstream_us');
const e2eNonStream = new Trend('e2e_nonstream_ms', true);
const e2eStream = new Trend('e2e_stream_ms', true);
const overheadNonStream = new Trend('overhead_nonstream_ms', true);

const FILLER = 'x'.repeat(1000);

function body(stream) {
  return JSON.stringify({
    model: MODEL,
    stream,
    max_tokens: 256,
    messages: [
      { role: 'system', content: 'You are a benchmark target.' },
      { role: 'user', content: FILLER },
    ],
  });
}

export default function () {
  const iteration = exec.scenario.iterationInTest;
  const stream = iteration % 2 === 0;
  const params = {
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${API_KEYS[iteration % API_KEYS.length]}`,
    },
    tags: { shape: stream ? 'stream' : 'nonstream' },
  };
  const res = http.post(`${GATEWAY_URL}/v1/chat/completions`, body(stream), params);
  const ok = check(res, {
    'status is 200': (r) => r.status === 200,
    'stream is terminated': (r) => !stream || r.body.includes('[DONE]'),
  });
  benchErrors.add(!ok);
  if (!ok) {
    return;
  }
  if (stream) {
    e2eStream.add(res.timings.duration);
    return;
  }
  e2eNonStream.add(res.timings.duration);
  const upstreamUs = Number(res.headers['X-Bench-Upstream-Us']);
  if (Number.isNaN(upstreamUs)) {
    missingUpstreamUs.add(1);
    return;
  }
  overheadNonStream.add(res.timings.duration - upstreamUs / 1000);
}

export function handleSummary(data) {
  return { [SUMMARY_OUT]: JSON.stringify(data, null, 2) };
}
