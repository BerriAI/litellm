import http from 'k6/http';
import exec from 'k6/execution';
import { check } from 'k6';
import { Counter, Rate, Trend } from 'k6/metrics';
import { textSummary } from 'https://jslib.k6.io/k6-summary/0.1.0/index.js';

const GATEWAY_URL = __ENV.GATEWAY_URL;
const DIRECT_URL = __ENV.DIRECT_URL;
const HOT_API_KEYS = (__ENV.HOT_API_KEYS || '').split(',').filter((key) => key !== '');
const BACKGROUND_API_KEYS = (__ENV.BACKGROUND_API_KEYS || '').split(',').filter((key) => key !== '');
const MODEL = __ENV.MODEL || 'bench';
const RATE = Number(__ENV.RATE || 150);
const GATEWAY_INSTANCES = Number(__ENV.GATEWAY_INSTANCES || 2);
const BACKGROUND_RATE = Number(__ENV.BACKGROUND_RATE_PER_INSTANCE || 500) * GATEWAY_INSTANCES;
const WARMUP_S = Number(__ENV.WARMUP_S || 120);
const SAMPLE_S = Number(__ENV.SAMPLE_S || 600);
const PRE_ALLOCATED_VUS = Number(__ENV.PRE_ALLOCATED_VUS || 200);
const MAX_VUS = Number(__ENV.MAX_VUS || 4000);
const SUMMARY_OUT = __ENV.SUMMARY_OUT || 'g3-summary.json';

const FAILURE_MS = 3600000;
const NON_STREAM_SHARE = 38 / (38 + 42);

if (!GATEWAY_URL || !DIRECT_URL || HOT_API_KEYS.length === 0 || BACKGROUND_API_KEYS.length === 0) {
  throw new Error(
    'GATEWAY_URL, DIRECT_URL, HOT_API_KEYS and BACKGROUND_API_KEYS (Zipf-weighted keys of the other organizations) are required',
  );
}

const arrival = (fn, rate, startTime, duration) => ({
  executor: 'constant-arrival-rate',
  exec: fn,
  rate,
  timeUnit: '1s',
  duration: `${duration}s`,
  startTime: `${startTime}s`,
  preAllocatedVUs: PRE_ALLOCATED_VUS,
  maxVUs: MAX_VUS,
});

export const options = {
  scenarios: {
    warmup: arrival('hot', RATE, 0, WARMUP_S),
    sample: arrival('hot', RATE, WARMUP_S, SAMPLE_S),
    direct_stream: arrival('directStream', RATE / 2, WARMUP_S, SAMPLE_S),
    background: arrival('background', BACKGROUND_RATE, 0, WARMUP_S + SAMPLE_S),
  },
  summaryTrendStats: ['min', 'med', 'p(90)', 'p(99)', 'max', 'count'],
  thresholds: {
    'bench_errors{scenario:sample}': ['rate<=0.0001'],
    'dropped_iterations{scenario:sample}': ['count==0'],
    'dropped_iterations{scenario:direct_stream}': ['count==0'],
    'dropped_iterations{scenario:background}': ['count==0'],
    'completed{scenario:sample}': [`count>=${Math.ceil(0.99 * RATE * SAMPLE_S)}`],
  },
};

http.setResponseCallback(http.expectedStatuses(200));

const benchErrors = new Rate('bench_errors');
const completed = new Counter('completed');
const missingUpstreamUs = new Counter('missing_upstream_us');
const e2eNonStream = new Trend('e2e_nonstream_ms', true);
const e2eStream = new Trend('e2e_stream_ms', true);
const e2eStreamDirect = new Trend('e2e_stream_direct_ms', true);
const overheadNonStream = new Trend('overhead_nonstream_ms', true);

const FILLER = 'x'.repeat(1000);

function body(stream) {
  return JSON.stringify({
    model: MODEL,
    stream,
    stream_options: stream ? { include_usage: true } : undefined,
    max_tokens: 256,
    messages: [
      { role: 'system', content: 'You are a benchmark target.' },
      { role: 'user', content: FILLER },
    ],
  });
}

function post(baseUrl, key, stream) {
  const headers = { 'Content-Type': 'application/json' };
  if (key) {
    headers.Authorization = `Bearer ${key}`;
  }
  const res = http.post(`${baseUrl}/v1/chat/completions`, body(stream), {
    headers,
    tags: { shape: stream ? 'stream' : 'nonstream' },
  });
  const ok = check(res, {
    'status is 200': (r) => r.status === 200,
    'stream is terminated': (r) => !stream || (typeof r.body === 'string' && r.body.includes('[DONE]')),
  });
  return { res, ok };
}

function record(stream, res, ok) {
  benchErrors.add(!ok);
  if (!ok) {
    (stream ? e2eStream : e2eNonStream).add(FAILURE_MS, { failed: 'true' });
    if (!stream) {
      overheadNonStream.add(FAILURE_MS, { failed: 'true' });
    }
    return;
  }
  completed.add(1);
  if (stream) {
    e2eStream.add(res.timings.duration);
    return;
  }
  e2eNonStream.add(res.timings.duration);
  const upstreamUs = Number(res.headers['X-Bench-Upstream-Us']);
  if (Number.isNaN(upstreamUs)) {
    missingUpstreamUs.add(1);
    overheadNonStream.add(FAILURE_MS, { failed: 'true' });
    return;
  }
  overheadNonStream.add(res.timings.duration - upstreamUs / 1000);
}

export function hot() {
  const iteration = exec.scenario.iterationInTest;
  const stream = iteration % 2 === 0;
  const key = HOT_API_KEYS[Math.floor(iteration / 2) % HOT_API_KEYS.length];
  const { res, ok } = post(GATEWAY_URL, key, stream);
  record(stream, res, ok);
}

export function directStream() {
  const { res, ok } = post(DIRECT_URL, null, true);
  benchErrors.add(!ok);
  e2eStreamDirect.add(ok ? res.timings.duration : FAILURE_MS, ok ? {} : { failed: 'true' });
}

export function background() {
  const iteration = exec.scenario.iterationInTest;
  const stream = Math.random() >= NON_STREAM_SHARE;
  const key = BACKGROUND_API_KEYS[iteration % BACKGROUND_API_KEYS.length];
  const { ok } = post(GATEWAY_URL, key, stream);
  benchErrors.add(!ok);
}

export function handleSummary(data) {
  return {
    stdout: textSummary(data, { indent: ' ', enableColors: false }),
    [SUMMARY_OUT]: JSON.stringify(data, null, 2),
  };
}
