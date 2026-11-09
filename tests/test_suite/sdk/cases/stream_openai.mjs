import OpenAI from "openai";

const baseURL = process.env.LITELLM_SDK_BASE_URL;
const args = JSON.parse(process.env.LITELLM_SDK_ARGS ?? "{}");

const client = new OpenAI({
  apiKey: process.env.LITELLM_SDK_KEY,
  baseURL: new URL("/v1", baseURL).href,
  maxRetries: 0,
  timeout: 30_000,
});

const report = { class: null, text: "", chunks: 0, usage: null, aborted: false };
try {
  const stream = await client.chat.completions.create({
    model: args.model,
    stream: true,
    stream_options: { include_usage: true },
    messages: [{ role: "user", content: "hi" }],
    max_completion_tokens: args.max_tokens ?? 32,
  });
  for await (const chunk of stream) {
    report.chunks += 1;
    report.text += chunk.choices?.[0]?.delta?.content ?? "";
    report.usage = chunk.usage ?? report.usage;
    if (args.abort_after_text && report.text.length > 0) {
      report.aborted = true;
      stream.controller.abort();
      break;
    }
  }
} catch (error) {
  report.class = error.constructor.name;
  report.is_api_error = error instanceof OpenAI.APIError;
  report.message = error.message;
}
console.log(JSON.stringify(report));
