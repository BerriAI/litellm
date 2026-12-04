import http from 'k6/http';
import exec from 'k6/execution';
import ws from 'k6/ws';
import { check } from 'k6';
import { Counter, Rate, Trend } from 'k6/metrics';
import { textSummary } from 'https://jslib.k6.io/k6-summary/0.1.0/index.js';

const GATEWAY_URL = __ENV.GATEWAY_URL;
const DIRECT_URL = __ENV.DIRECT_URL;
const HOT_API_KEYS = (__ENV.HOT_API_KEYS || '').split(',').filter((key) => key !== '');
// The background keys of the other organizations with their cumulative adr_007 section 4 Zipf
// weights, one `<key><TAB><cumulative weight>` line per key as written by bench_seed. A file
// replaces an environment string, whose size the operating system limits.
const BACKGROUND_KEYS_FILE = __ENV.BACKGROUND_KEYS_FILE || '';

function loadWeighted(path) {
  if (path === '') {
    throw new Error('BACKGROUND_KEYS_FILE (written by bench_seed) is required');
  }
  const keys = [];
  const cumulative = [];
  for (const line of open(path).split('\n')) {
    if (line === '') {
      continue;
    }
    const [key, weight] = line.split('\t');
    keys.push(key);
    cumulative.push(Number(weight));
  }
  if (keys.length === 0) {
    throw new Error(`${path} holds no key`);
  }
  return { keys, cumulative };
}

const BACKGROUND = loadWeighted(BACKGROUND_KEYS_FILE);

// The key whose cumulative weight first exceeds u, u in [0, 1).
function pickBackgroundAt(u) {
  let low = 0;
  let high = BACKGROUND.keys.length - 1;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (BACKGROUND.cumulative[mid] > u) {
      high = mid;
    } else {
      low = mid + 1;
    }
  }
  return BACKGROUND.keys[low];
}

// A low-discrepancy sequence over the iteration number keeps the shares exact without a random
// number per request.
const GOLDEN_RATIO_CONJUGATE = 0.6180339887498949;
const pickBackground = (iteration) => pickBackgroundAt((iteration * GOLDEN_RATIO_CONJUGATE) % 1);
const MODEL = __ENV.MODEL || 'bench';
const RATE = Number(__ENV.RATE || 150);
const GATEWAY_INSTANCES = Number(__ENV.GATEWAY_INSTANCES || 2);
const BACKGROUND_RATE = Number(__ENV.BACKGROUND_RATE_PER_INSTANCE || 500) * GATEWAY_INSTANCES;
const WARMUP_S = Number(__ENV.WARMUP_S || 120);
const SAMPLE_S = Number(__ENV.SAMPLE_S || 600);
const PRE_ALLOCATED_VUS = Number(__ENV.PRE_ALLOCATED_VUS || 200);
const MAX_VUS = Number(__ENV.MAX_VUS || 4000);
const SUMMARY_OUT = __ENV.SUMMARY_OUT || 'g3-summary.json';
// The P4 families (Background Responses, managed resources, asynchronous jobs, Realtime sessions)
// are this share of the whole mix (adr_007 G3), split among four scenarios.
const P4_SHARE = 0.165;
const P4_RATE = (RATE * P4_SHARE) / (1 - P4_SHARE);
const P4_SPLIT = { responsesBackground: 0.4, resource: 0.3, asyncJob: 0.2, realtimeSession: 0.1 };
const WS_URL = (__ENV.WS_URL || GATEWAY_URL).replace(/^http/, 'ws');
const P4_MODEL = __ENV.P4_MODEL || MODEL;
const REALTIME_MODEL = __ENV.REALTIME_MODEL || P4_MODEL;

const FAILURE_MS = 3600000;
const NON_STREAM_SHARE = 38 / (38 + 42);

if (!GATEWAY_URL || !DIRECT_URL || HOT_API_KEYS.length === 0) {
  throw new Error(
    'GATEWAY_URL, DIRECT_URL, HOT_API_KEYS and BACKGROUND_KEYS_FILE (Zipf-weighted keys of the other organizations) are required',
  );
}

const arrival = (fn, rate, startTime, duration, timeUnit = '1s') => ({
  executor: 'constant-arrival-rate',
  exec: fn,
  rate,
  timeUnit,
  duration: `${duration}s`,
  startTime: `${startTime}s`,
  preAllocatedVUs: PRE_ALLOCATED_VUS,
  maxVUs: MAX_VUS,
});

// A per-minute rate keeps the share exact where the per-second one would not be a whole number.
const p4Arrival = (fn, split) =>
  arrival(fn, Math.max(1, Math.round(P4_RATE * split * 60)), WARMUP_S, SAMPLE_S, '1m');

export const options = {
  scenarios: {
    warmup: arrival('hot', RATE, 0, WARMUP_S),
    sample: arrival('hot', RATE, WARMUP_S, SAMPLE_S),
    direct_stream: arrival('directStream', RATE / 2, WARMUP_S, SAMPLE_S),
    background: arrival('background', BACKGROUND_RATE, 0, WARMUP_S + SAMPLE_S),
    responses_background: p4Arrival('responsesBackground', P4_SPLIT.responsesBackground),
    resource: p4Arrival('resource', P4_SPLIT.resource),
    async_job: p4Arrival('asyncJob', P4_SPLIT.asyncJob),
    realtime_session: p4Arrival('realtimeSession', P4_SPLIT.realtimeSession),
  },
  summaryTrendStats: ['min', 'med', 'p(90)', 'p(99)', 'max', 'count'],
  thresholds: {
    'bench_errors{scenario:sample}': ['rate<=0.0001'],
    'dropped_iterations{scenario:sample}': ['count==0'],
    'dropped_iterations{scenario:direct_stream}': ['count==0'],
    'dropped_iterations{scenario:background}': ['count==0'],
    'dropped_iterations{scenario:responses_background}': ['count==0'],
    'dropped_iterations{scenario:resource}': ['count==0'],
    'dropped_iterations{scenario:async_job}': ['count==0'],
    'dropped_iterations{scenario:realtime_session}': ['count==0'],
    'p4_errors': ['rate<=0.001'],
    'completed{scenario:sample}': [`count>=${Math.ceil(0.99 * RATE * SAMPLE_S)}`],
  },
};

http.setResponseCallback(http.expectedStatuses(200));

const benchErrors = new Rate('bench_errors');
const p4Errors = new Rate('p4_errors');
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
  const key = pickBackground(iteration);
  const { ok } = post(GATEWAY_URL, key, stream);
  benchErrors.add(!ok);
}

function p4Get(path) {
  const key = pickBackground(exec.scenario.iterationInTest);
  return http.get(`${GATEWAY_URL}${path}`, { headers: { Authorization: `Bearer ${key}` } });
}

export function responsesBackground() {
  const iteration = exec.scenario.iterationInTest;
  const key = pickBackground(iteration);
  const headers = { 'Content-Type': 'application/json', Authorization: `Bearer ${key}` };
  const created = http.post(
    `${GATEWAY_URL}/v1/responses`,
    JSON.stringify({ model: P4_MODEL, input: 'hi', background: true, store: true, max_output_tokens: 16 }),
    { headers },
  );
  let ok = check(created, { 'background create is 200': (r) => r.status === 200 });
  if (ok) {
    const polled = http.get(`${GATEWAY_URL}/v1/responses/${created.json('id')}`, { headers });
    ok = check(polled, { 'background poll is 200': (r) => r.status === 200 });
  }
  p4Errors.add(!ok);
}

export function resource() {
  const res = p4Get('/v1/files?limit=1');
  p4Errors.add(!check(res, { 'file list is 200': (r) => r.status === 200 }));
}

export function asyncJob() {
  const res = p4Get('/v1/batches?limit=1');
  p4Errors.add(!check(res, { 'batch list is 200': (r) => r.status === 200 }));
}

export function realtimeSession() {
  const iteration = exec.scenario.iterationInTest;
  const key = pickBackground(iteration);
  const res = ws.connect(
    `${WS_URL}/v1/realtime?model=${REALTIME_MODEL}`,
    { headers: { Authorization: `Bearer ${key}` } },
    (socket) => {
      socket.on('open', () => socket.setTimeout(() => socket.close(), 1000));
    },
  );
  p4Errors.add(!check(res, { 'realtime upgrade is 101': (r) => r && r.status === 101 }));
}

export function handleSummary(data) {
  return {
    stdout: textSummary(data, { indent: ' ', enableColors: false }),
    [SUMMARY_OUT]: JSON.stringify(data, null, 2),
  };
}
