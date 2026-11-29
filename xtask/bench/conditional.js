import http from 'k6/http';
import exec from 'k6/execution';
import { check } from 'k6';
import { Rate, Trend } from 'k6/metrics';

const GATEWAY_URL = __ENV.GATEWAY_URL;
const API_KEYS = (__ENV.API_KEYS || '').split(',').filter((key) => key !== '');
const COLD_API_KEYS = (__ENV.COLD_API_KEYS || '').split(',').filter((key) => key !== '');
const PREVIOUS_RESPONSE_IDS = (__ENV.PREVIOUS_RESPONSE_IDS || '').split(',').filter((id) => id !== '');
const MANAGED_FILE_IDS = (__ENV.MANAGED_FILE_IDS || '').split(',').filter((id) => id !== '');
const BATCH_IDS = (__ENV.BATCH_IDS || '').split(',').filter((id) => id !== '');
const IMAGE_URL = __ENV.IMAGE_URL || '';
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
  const res = item.run(exec.scenario.iterationInTest);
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
