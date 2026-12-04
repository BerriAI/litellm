import http from 'k6/http';
import exec from 'k6/execution';
import ws from 'k6/ws';
import { check, sleep } from 'k6';
import { Counter, Rate, Trend } from 'k6/metrics';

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
const GATEWAY_INSTANCES = Number(__ENV.GATEWAY_INSTANCES || 2);
const RATE_FACTOR = Number(__ENV.RATE_FACTOR || 1.0);
const RATE_PER_INSTANCE = 1000;
const REALTIME_SESSIONS_PER_INSTANCE = 200;
const REALTIME_HOT_SHARE = 0.2;
const REALTIME_THINK_MS = 3000;
const HOT_BILLING_SHARE = 0.05;
const WARMUP_S = Number(__ENV.WARMUP_S || 120);
const SAMPLE_S = Number(__ENV.SAMPLE_S || 600);
const PRE_ALLOCATED_VUS = Number(__ENV.PRE_ALLOCATED_VUS || 400);
const MAX_VUS = Number(__ENV.MAX_VUS || 8000);
const SUMMARY_OUT = __ENV.SUMMARY_OUT || 'mixed-summary.json';
const WS_URL = (__ENV.WS_URL || GATEWAY_URL || '').replace(/^http/, 'ws');
const REALTIME_MODEL = __ENV.REALTIME_MODEL || MODEL;

const FAILURE_MS = 3600000;
const TOTAL_RATE = RATE_PER_INSTANCE * GATEWAY_INSTANCES * RATE_FACTOR;
// adr_007 section 4 shares in permille: 38 / 42 / 4 / 4 / 8.5 / 3 / 0.5 percent.
const SHAPES = [
  { name: 'call_nonstream', permille: 380 },
  { name: 'call_stream', permille: 420 },
  { name: 'bg_create', permille: 40 },
  { name: 'bg_poll', permille: 40 },
  { name: 'resource_get', permille: 85 },
  { name: 'resource_create', permille: 30 },
  { name: 'asyncjob_create', permille: 5 },
];

if (!GATEWAY_URL || HOT_API_KEYS.length === 0) {
  throw new Error(
    'GATEWAY_URL, HOT_API_KEYS and BACKGROUND_KEYS_FILE (keys of the other organizations, Zipf-weighted by repetition) are required',
  );
}

const arrival = (startTime, duration) => ({
  executor: 'constant-arrival-rate',
  exec: 'mixed',
  rate: TOTAL_RATE,
  timeUnit: '1s',
  duration: `${duration}s`,
  startTime: `${startTime}s`,
  preAllocatedVUs: PRE_ALLOCATED_VUS,
  maxVUs: MAX_VUS,
});

export const options = {
  scenarios: {
    warmup: arrival(0, WARMUP_S),
    sample: arrival(WARMUP_S, SAMPLE_S),
    realtime: {
      executor: 'constant-vus',
      exec: 'realtimeSession',
      vus: Math.max(1, Math.round(REALTIME_SESSIONS_PER_INSTANCE * GATEWAY_INSTANCES * RATE_FACTOR)),
      duration: `${WARMUP_S + SAMPLE_S}s`,
    },
  },
  summaryTrendStats: ['min', 'med', 'p(90)', 'p(99)', 'max', 'count'],
  thresholds: {
    'dropped_iterations{scenario:sample}': ['count==0'],
    'mixed_errors{scenario:sample}': ['rate<=0.0001'],
  },
};

http.setResponseCallback(http.expectedStatuses(200));

const mixedErrors = new Rate('mixed_errors');
const realtimeErrors = new Rate('realtime_errors');
const completed = new Counter('completed');
const trends = Object.fromEntries(SHAPES.map((shape) => [shape.name, new Trend(`shape_${shape.name}_ms`, true)]));

const FILLER = 'x'.repeat(1000);
let vuState = { pollId: null, pollKey: null, batchFile: null };

function pickKey() {
  if (Math.random() < HOT_BILLING_SHARE) {
    return HOT_API_KEYS[Math.floor(Math.random() * HOT_API_KEYS.length)];
  }
  return pickBackgroundAt(Math.random());
}

function authHeaders(key, extra = {}) {
  return { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json', ...extra };
}

function shapeFor(iteration) {
  let slot = iteration % 1000;
  for (const shape of SHAPES) {
    if (slot < shape.permille) {
      return shape.name;
    }
    slot -= shape.permille;
  }
  return SHAPES[0].name;
}

function chat(key, stream) {
  const res = http.post(
    `${GATEWAY_URL}/v1/chat/completions`,
    JSON.stringify({
      model: MODEL,
      stream,
      stream_options: stream ? { include_usage: true } : undefined,
      max_tokens: 256,
      messages: [
        { role: 'system', content: 'You are a benchmark target.' },
        { role: 'user', content: FILLER },
      ],
    }),
    { headers: authHeaders(key) },
  );
  const ok = check(res, {
    'status is 200': (r) => r.status === 200,
    'stream is terminated': (r) => !stream || (typeof r.body === 'string' && r.body.includes('[DONE]')),
  });
  return { res, ok };
}

function backgroundCreate(key) {
  return http.post(
    `${GATEWAY_URL}/v1/responses`,
    JSON.stringify({ model: MODEL, input: 'hi', background: true, store: true, max_output_tokens: 16 }),
    { headers: authHeaders(key) },
  );
}

function runShape(name) {
  const key = pickKey();
  switch (name) {
    case 'call_nonstream':
      return chat(key, false);
    case 'call_stream':
      return chat(key, true);
    case 'bg_create': {
      const res = backgroundCreate(key);
      return { res, ok: check(res, { 'create is 200': (r) => r.status === 200 }) };
    }
    case 'bg_poll': {
      if (vuState.pollId === null) {
        const created = backgroundCreate(key);
        vuState = { ...vuState, pollId: created.status === 200 ? created.json('id') : null, pollKey: key };
      }
      if (vuState.pollId === null) {
        return { res: null, ok: false };
      }
      const res = http.get(`${GATEWAY_URL}/v1/responses/${vuState.pollId}`, { headers: authHeaders(vuState.pollKey) });
      return { res, ok: check(res, { 'poll is 200': (r) => r.status === 200 }) };
    }
    case 'resource_get': {
      const res = http.get(`${GATEWAY_URL}/v1/files?limit=1`, { headers: authHeaders(key) });
      return { res, ok: check(res, { 'file list is 200': (r) => r.status === 200 }) };
    }
    case 'resource_create': {
      const res = http.post(
        `${GATEWAY_URL}/v1/files`,
        { purpose: 'batch', file: http.file('{"custom_id":"a"}\n', 'input.jsonl', 'application/jsonl') },
        { headers: { Authorization: `Bearer ${key}` } },
      );
      return { res, ok: check(res, { 'file create is 200': (r) => r.status === 200 }) };
    }
    default: {
      if (vuState.batchFile === null) {
        const uploaded = http.post(
          `${GATEWAY_URL}/v1/files`,
          { purpose: 'batch', file: http.file('{"custom_id":"a"}\n', 'input.jsonl', 'application/jsonl') },
          { headers: { Authorization: `Bearer ${key}` } },
        );
        vuState = { ...vuState, batchFile: uploaded.status === 200 ? uploaded.json('id') : null, pollKey: key };
      }
      if (vuState.batchFile === null) {
        return { res: null, ok: false };
      }
      const res = http.post(
        `${GATEWAY_URL}/v1/batches`,
        JSON.stringify({ input_file_id: vuState.batchFile, endpoint: '/v1/chat/completions', completion_window: '24h' }),
        { headers: authHeaders(vuState.pollKey) },
      );
      return { res, ok: check(res, { 'batch create is 200': (r) => r.status === 200 }) };
    }
  }
}

export function mixed() {
  const name = shapeFor(exec.scenario.iterationInTest);
  const { res, ok } = runShape(name);
  mixedErrors.add(!ok);
  if (!ok || res === null) {
    trends[name].add(FAILURE_MS, { failed: 'true' });
    return;
  }
  completed.add(1);
  trends[name].add(res.timings.duration);
}

export function realtimeSession() {
  const hot = Math.random() < REALTIME_HOT_SHARE;
  const key = hot ? HOT_API_KEYS[exec.vu.idInTest % HOT_API_KEYS.length] : pickBackgroundAt(Math.random());
  const res = ws.connect(
    `${WS_URL}/v1/realtime?model=${REALTIME_MODEL}`,
    { headers: { Authorization: `Bearer ${key}` } },
    (socket) => {
      const turn = () => socket.send(JSON.stringify({ type: 'response.create' }));
      socket.on('open', turn);
      socket.on('message', (data) => {
        if (JSON.parse(data).type === 'response.done') {
          socket.setTimeout(turn, REALTIME_THINK_MS);
        }
      });
      socket.setTimeout(() => socket.close(), (WARMUP_S + SAMPLE_S) * 1000);
    },
  );
  realtimeErrors.add(!check(res, { 'realtime upgrade is 101': (r) => r && r.status === 101 }));
  sleep(1);
}

export function handleSummary(data) {
  return {
    [SUMMARY_OUT]: JSON.stringify(data, null, 2),
  };
}
