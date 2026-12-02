import http from 'k6/http';
import exec from 'k6/execution';
import ws from 'k6/ws';
import { check } from 'k6';
import { Rate, Trend } from 'k6/metrics';

const GATEWAY_URL = __ENV.GATEWAY_URL;
const API_KEYS = (__ENV.API_KEYS || '').split(',').filter((key) => key !== '');
const COLD_API_KEYS = (__ENV.COLD_API_KEYS || '').split(',').filter((key) => key !== '');
const PREVIOUS_RESPONSE_IDS = (__ENV.PREVIOUS_RESPONSE_IDS || '').split(',').filter((id) => id !== '');
const MANAGED_FILE_IDS = (__ENV.MANAGED_FILE_IDS || '').split(',').filter((id) => id !== '');
const BATCH_IDS = (__ENV.BATCH_IDS || '').split(',').filter((id) => id !== '');
const IMAGE_URL = __ENV.IMAGE_URL || '';
// Keys whose limit policy meters tokens, so the post-call counter correction runs.
const RATE_LIMITED_API_KEYS = (__ENV.RATE_LIMITED_API_KEYS || '').split(',').filter((key) => key !== '');
// Model groups the operator configured for one conditional path each; an unset name leaves the
// row unmeasured.
const COOLDOWN_MODEL = __ENV.COOLDOWN_MODEL || '';
const ATTACHED_MODEL = __ENV.ATTACHED_MODEL || '';
const REBOUND_MODEL = __ENV.REBOUND_MODEL || '';
const CACHE_MODEL = __ENV.CACHE_MODEL || '';
const LONG_STREAM_MODEL = __ENV.LONG_STREAM_MODEL || '';
const POST_GUARDRAIL_MODEL = __ENV.POST_GUARDRAIL_MODEL || '';
const FALLBACK_MODEL = __ENV.FALLBACK_MODEL || '';
const TRANSCRIPTION_GUARDRAIL_MODEL = __ENV.TRANSCRIPTION_GUARDRAIL_MODEL || '';
const WS_URL = (__ENV.WS_URL || GATEWAY_URL || '').replace(/^http/, 'ws');
const TURN_TIMEOUT_MS = Number(__ENV.TURN_TIMEOUT_MS || 30000);
const MODEL = __ENV.MODEL || 'bench';
const RATE = Number(__ENV.RATE || 50);
const DURATION_S = Number(__ENV.DURATION_S || 120);
const SUMMARY_OUT = __ENV.SUMMARY_OUT || 'conditional.json';
const SKIP = (__ENV.SKIP_ITEMS || '').split(',').filter((item) => item !== '');

if (!GATEWAY_URL || API_KEYS.length === 0) {
  throw new Error('GATEWAY_URL and API_KEYS are required');
}

const pick = (list, iteration) => list[iteration % list.length];
const chatBody = (extra = {}) =>
  JSON.stringify({ model: MODEL, max_tokens: 64, messages: [{ role: 'user', content: 'hi' }], ...extra });
const post = (path, body, key) =>
  http.post(`${GATEWAY_URL}${path}`, body, {
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${key}` },
  });
const get = (path, key) => http.get(`${GATEWAY_URL}${path}`, { headers: { Authorization: `Bearer ${key}` } });
const named = (model) => (model === '' ? [] : [model]);
// One realtime turn: response.create, then the time until response.done. A turn that does not
// finish inside TURN_TIMEOUT_MS is an error charged at the timeout.
const realtimeTurn = (model, key) => {
  let started = 0;
  let elapsed = null;
  const res = ws.connect(
    `${WS_URL}/v1/realtime?model=${model}`,
    { headers: { Authorization: `Bearer ${key}` } },
    (socket) => {
      socket.on('open', () => {
        started = Date.now();
        socket.send(JSON.stringify({ type: 'response.create' }));
      });
      socket.on('message', (data) => {
        let event = {};
        try {
          event = JSON.parse(data);
        } catch (e) {
          return;
        }
        if (event.type === 'response.done') {
          elapsed = Date.now() - started;
          socket.close();
        }
      });
      socket.setTimeout(() => socket.close(), TURN_TIMEOUT_MS);
    },
  );
  return { ok: Boolean(res) && res.status === 101 && elapsed !== null, ms: elapsed === null ? TURN_TIMEOUT_MS : elapsed };
};

// Each item is one conditional row of design section 10. A row whose inputs are not supplied is
// not measured and the summary says so, it is never reported as zero.
const ITEMS = [
  { name: 'auth_origin_fetch', needs: COLD_API_KEYS, run: (i) => post('/v1/chat/completions', chatBody(), pick(COLD_API_KEYS, i)) },
  { name: 'end_user_policy', needs: API_KEYS, run: (i) => post('/v1/chat/completions', chatBody({ user: `bench-end-user-${i % 1000}` }), pick(API_KEYS, i)) },
  {
    name: 'responses_history_expansion',
    needs: PREVIOUS_RESPONSE_IDS,
    run: (i) =>
      post('/v1/responses', JSON.stringify({ model: MODEL, input: 'hi', previous_response_id: pick(PREVIOUS_RESPONSE_IDS, i) }), pick(API_KEYS, i)),
  },
  {
    name: 'managed_resource_reference',
    needs: MANAGED_FILE_IDS,
    run: (i) =>
      post('/v1/chat/completions', chatBody({ messages: [{ role: 'user', content: [{ type: 'file', file: { file_id: pick(MANAGED_FILE_IDS, i) } }] }] }), pick(API_KEYS, i)),
  },
  {
    name: 'multimodal_image_fetch',
    needs: IMAGE_URL === '' ? [] : [IMAGE_URL],
    run: (i) =>
      post('/v1/chat/completions', chatBody({ messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url: IMAGE_URL } }] }] }), pick(API_KEYS, i)),
  },
  { name: 'exact_input_count', needs: API_KEYS, run: (i) => post('/v1/messages/count_tokens', JSON.stringify({ model: MODEL, messages: [{ role: 'user', content: 'hi' }] }), pick(API_KEYS, i)) },
  { name: 'embeddings_fan_out', needs: API_KEYS, run: (i) => post('/v1/embeddings', JSON.stringify({ model: MODEL, input: ['a', 'b', 'c', 'd'] }), pick(API_KEYS, i)) },
  { name: 'cancel_background_response', needs: PREVIOUS_RESPONSE_IDS, run: (i) => post(`/v1/responses/${pick(PREVIOUS_RESPONSE_IDS, i)}/cancel`, '{}', pick(API_KEYS, i)) },
  { name: 'streamed_response_resume', needs: PREVIOUS_RESPONSE_IDS, run: (i) => get(`/v1/responses/${pick(PREVIOUS_RESPONSE_IDS, i)}?stream=true`, pick(API_KEYS, i)) },
  { name: 'batch_cancel', needs: BATCH_IDS, run: (i) => post(`/v1/batches/${pick(BATCH_IDS, i)}/cancel`, '{}', pick(API_KEYS, i)) },
  { name: 'provider_view_resource_get', needs: MANAGED_FILE_IDS, run: (i) => get(`/v1/files/${pick(MANAGED_FILE_IDS, i)}/content`, pick(API_KEYS, i)) },
  {
    name: 'rate_limit_compensation',
    needs: RATE_LIMITED_API_KEYS,
    run: (i) => post('/v1/chat/completions', chatBody(), pick(RATE_LIMITED_API_KEYS, i)),
  },
  { name: 'cooldown_probe', needs: named(COOLDOWN_MODEL), run: (i) => post('/v1/chat/completions', chatBody({ model: COOLDOWN_MODEL }), pick(API_KEYS, i)) },
  { name: 'pre_attached_dispatch', needs: named(ATTACHED_MODEL), run: (i) => post('/v1/chat/completions', chatBody({ model: ATTACHED_MODEL }), pick(API_KEYS, i)) },
  { name: 'rebound', needs: named(REBOUND_MODEL), run: (i) => post('/v1/chat/completions', chatBody({ model: REBOUND_MODEL }), pick(API_KEYS, i)) },
  // The first request of the run fills the cache, every later one is a hit.
  {
    name: 'l2_exact_cache',
    needs: named(CACHE_MODEL),
    run: (i) => post('/v1/chat/completions', chatBody({ model: CACHE_MODEL, temperature: 0 }), pick(API_KEYS, i)),
  },
  {
    name: 'lease_renewal',
    needs: named(LONG_STREAM_MODEL),
    run: (i) => post('/v1/chat/completions', chatBody({ model: LONG_STREAM_MODEL, stream: true }), pick(API_KEYS, i)),
  },
  { name: 'post_guardrail', needs: named(POST_GUARDRAIL_MODEL), run: (i) => post('/v1/chat/completions', chatBody({ model: POST_GUARDRAIL_MODEL }), pick(API_KEYS, i)) },
  // The operator configures the first deployment of the group to fail, so every call retries.
  { name: 'retry_fallback', needs: named(FALLBACK_MODEL), run: (i) => post('/v1/chat/completions', chatBody({ model: FALLBACK_MODEL }), pick(API_KEYS, i)) },
  {
    name: 'transcription_guardrail_turn',
    needs: named(TRANSCRIPTION_GUARDRAIL_MODEL),
    turn: (i) => realtimeTurn(TRANSCRIPTION_GUARDRAIL_MODEL, pick(API_KEYS, i)),
  },
].filter((item) => !SKIP.includes(item.name));

const measured = ITEMS.filter((item) => item.needs.length > 0);
const skipped = ITEMS.filter((item) => item.needs.length === 0).map((item) => item.name);

const trends = Object.fromEntries(measured.map((item) => [item.name, new Trend(`cond_${item.name}_ms`, true)]));
const errors = Object.fromEntries(measured.map((item) => [item.name, new Rate(`cond_${item.name}_errors`)]));

export const options = {
  scenarios: Object.fromEntries(
    measured.map((item, index) => [
      `cond_${item.name}`,
      {
        executor: 'constant-arrival-rate',
        exec: 'condition',
        rate: RATE,
        timeUnit: '1s',
        duration: `${DURATION_S}s`,
        startTime: `${index * (DURATION_S + 5)}s`,
        preAllocatedVUs: 20,
        maxVUs: 400,
        tags: { item: item.name },
      },
    ]),
  ),
  summaryTrendStats: ['med', 'p(99)', 'count'],
};

export function condition() {
  const name = exec.scenario.name.replace(/^cond_/, '');
  const item = measured.find((candidate) => candidate.name === name);
  const iteration = exec.scenario.iterationInTest;
  if (item.turn) {
    const turn = item.turn(iteration);
    errors[name].add(!turn.ok);
    trends[name].add(turn.ms);
    return;
  }
  const res = item.run(iteration);
  const ok = check(res, { 'status is 200': (r) => r.status === 200 });
  errors[name].add(!ok);
  trends[name].add(res.timings.duration);
}

export function handleSummary(data) {
  const rows = measured.map((item) => {
    const trend = data.metrics[`cond_${item.name}_ms`];
    const rate = data.metrics[`cond_${item.name}_errors`];
    return {
      item: item.name,
      p50_ms: trend ? trend.values.med : null,
      p99_ms: trend ? trend.values['p(99)'] : null,
      error_rate: rate ? rate.values.rate : null,
    };
  });
  return { [SUMMARY_OUT]: JSON.stringify({ measured: rows, not_measured: skipped }, null, 2) };
}
