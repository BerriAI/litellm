import Anthropic from "@anthropic-ai/sdk";

const baseURL = process.env.LITELLM_SDK_BASE_URL;
const args = JSON.parse(process.env.LITELLM_SDK_ARGS ?? "{}");

const client = new Anthropic({
  apiKey: process.env.LITELLM_SDK_KEY,
  baseURL,
  maxRetries: 0,
  timeout: 30_000,
});

const report = { class: null, text: "", events: [], usage: null };
try {
  const stream = await client.messages.create({
    model: args.model,
    max_tokens: args.max_tokens ?? 32,
    stream: true,
    messages: [{ role: "user", content: "hi" }],
  });
  for await (const event of stream) {
    report.events.push(event.type);
    if (event.type === "content_block_delta" && event.delta.type === "text_delta") {
      report.text += event.delta.text;
    }
    if (event.type === "message_delta") {
      report.usage = event.usage;
    }
  }
} catch (error) {
  report.class = error.constructor.name;
  report.is_api_error = error instanceof Anthropic.APIError;
  report.message = error.message;
}
console.log(JSON.stringify(report));
