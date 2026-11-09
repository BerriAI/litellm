import OpenAI from "openai";

const baseURL = process.env.LITELLM_SDK_BASE_URL;
const args = JSON.parse(process.env.LITELLM_SDK_ARGS ?? "{}");

const client = new OpenAI({
  apiKey: process.env.LITELLM_SDK_KEY,
  baseURL: new URL("/v1", baseURL).href,
  maxRetries: 0,
  timeout: 30_000,
});

const failure = (error) => ({
  class: error.constructor.name,
  is_api_error: error instanceof OpenAI.APIError,
  status: error.status ?? null,
  type: error.type ?? null,
  code: error.code ?? null,
  message: error.message,
});

const attempt = async (call) => {
  try {
    return { ok: true, value: await call() };
  } catch (error) {
    return { ok: false, error: failure(error) };
  }
};

const missing = await attempt(() => client.responses.retrieve(args.id));
const removed = await attempt(() => client.responses.delete(args.id));
const continued = await attempt(() =>
  client.responses.create({
    model: args.model,
    input: "hi",
    previous_response_id: args.id,
    max_output_tokens: 16,
  }),
);
const outcome = (result) => (result.ok ? { ok: true } : result.error);
console.log(
  JSON.stringify({
    retrieve: outcome(missing),
    delete: outcome(removed),
    continue: outcome(continued),
  }),
);
