import OpenAI from "openai";
import { OpenAIRealtimeWebSocket } from "openai/realtime/websocket";

const baseURL = process.env.LITELLM_SDK_BASE_URL;
const args = JSON.parse(process.env.LITELLM_SDK_ARGS ?? "{}");

const client = new OpenAI({
  apiKey: process.env.LITELLM_SDK_KEY,
  baseURL: new URL("/v1", baseURL).href,
  maxRetries: 0,
  timeout: 30_000,
  dangerouslyAllowBrowser: true,
});

let secret;
try {
  await client.realtime.clientSecrets.create({ session: { type: "realtime", model: args.model } });
  secret = { ok: true };
} catch (error) {
  secret = {
    ok: false,
    class: error.constructor.name,
    is_api_error: error instanceof OpenAI.APIError,
    status: error.status ?? null,
  };
}

const connect = (model) =>
  new Promise((resolve) => {
    const socket = new OpenAIRealtimeWebSocket({ model }, client);
    let opened = false;
    const done = (state) => resolve({ opened, state });
    socket.on("error", () => done("error"));
    socket.socket.addEventListener("open", () => {
      opened = true;
      socket.close();
    });
    socket.socket.addEventListener("close", () => done("closed"));
    setTimeout(() => done("timeout"), 10_000);
  });

const websocket = await connect(args.model);
console.log(JSON.stringify({ client_secret: secret, websocket }));
process.exit(0);
