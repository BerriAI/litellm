const baseURL = process.env.LITELLM_SDK_BASE_URL;
const args = JSON.parse(process.env.LITELLM_SDK_ARGS ?? "{}");
const key = args.use_wrong_key ? "sk-not-a-real-key" : process.env.LITELLM_SDK_KEY;

// The official SDK's native WebSocket offers exactly these two subprotocols (openai/realtime/
// websocket.mjs) but refuses a URL that is not wss:, so the same handshake is made here with the
// runtime's WebSocket over ws:.
const url = new URL("/v1/realtime", baseURL);
url.protocol = "ws:";
url.searchParams.set("model", args.model);

const outcome = await new Promise((resolve) => {
  const socket = new WebSocket(url, ["realtime", `openai-insecure-api-key.${key}`]);
  let opened = false;
  let protocol = null;
  const done = (state) => resolve({ opened, state, protocol });
  socket.addEventListener("error", () => done("error"));
  socket.addEventListener("open", () => {
    opened = true;
    protocol = socket.protocol;
    socket.close();
  });
  socket.addEventListener("close", () => done("closed"));
  setTimeout(() => done("timeout"), 10_000);
});
console.log(JSON.stringify(outcome));
process.exit(0);
