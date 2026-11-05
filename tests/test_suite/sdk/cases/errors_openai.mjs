import OpenAI from "openai";

const baseURL = process.env.LITELLM_SDK_BASE_URL;
const args = JSON.parse(process.env.LITELLM_SDK_ARGS ?? "{}");

const client = new OpenAI({
  apiKey: process.env.LITELLM_SDK_KEY,
  baseURL: new URL("/v1", baseURL).href,
  maxRetries: 0,
  timeout: 30_000,
});

let report;
try {
  await client.chat.completions.create(
    {
      model: args.model,
      messages: [{ role: "user", content: "hi" }],
      max_completion_tokens: 16,
    },
    { headers: args.headers ?? {} },
  );
  report = { class: null };
} catch (error) {
  report = {
    class: error.constructor.name,
    is_api_error: error instanceof OpenAI.APIError,
    status: error.status ?? null,
    type: error.type ?? null,
    code: error.code ?? null,
    param: error.param ?? null,
    message: error.message,
    retry_after_ms: error.headers?.get("retry-after-ms") ?? null,
    retry_after: error.headers?.get("retry-after") ?? null,
  };
}
console.log(JSON.stringify(report));
