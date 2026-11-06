import Anthropic from "@anthropic-ai/sdk";

const baseURL = process.env.LITELLM_SDK_BASE_URL;
const args = JSON.parse(process.env.LITELLM_SDK_ARGS ?? "{}");

const client = new Anthropic({
  apiKey: process.env.LITELLM_SDK_KEY,
  baseURL,
  maxRetries: 0,
  timeout: 30_000,
});

let report;
try {
  await client.messages.create(
    {
      model: args.model,
      max_tokens: 16,
      messages: [{ role: "user", content: "hi" }],
    },
    { headers: args.headers ?? {} },
  );
  report = { class: null };
} catch (error) {
  report = {
    class: error.constructor.name,
    is_api_error: error instanceof Anthropic.APIError,
    status: error.status ?? null,
    envelope_type: error.error?.type ?? null,
    type: error.error?.error?.type ?? null,
    code: error.error?.error?.code ?? null,
    message: error.error?.error?.message ?? null,
    retry_after_ms: error.headers?.get("retry-after-ms") ?? null,
    retry_after: error.headers?.get("retry-after") ?? null,
  };
}
console.log(JSON.stringify(report));
