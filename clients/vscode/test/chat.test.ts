import assert from "node:assert/strict";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { test } from "node:test";
import { GatewayHttpError, streamChat, toWireMessages, type ChatPart } from "../src/chat.ts";
import type { GatewayConfig } from "../src/config.ts";

type Handler = (request: IncomingMessage, response: ServerResponse, body: string) => void;

const withGateway = async <T>(handler: Handler, run: (config: GatewayConfig) => Promise<T>): Promise<T> => {
  const server: Server = createServer((request, response) => {
    const chunks: Buffer[] = [];
    request.on("data", (chunk: Buffer) => chunks.push(chunk));
    request.on("end", () => handler(request, response, Buffer.concat(chunks).toString("utf8")));
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  try {
    return await run({ baseUrl: new URL(`http://127.0.0.1:${port}`), apiKey: "sk-test-key" });
  } finally {
    server.closeAllConnections();
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
};

const collect = async (parts: AsyncIterable<ChatPart>): Promise<ChatPart[]> => {
  const out: ChatPart[] = [];
  for await (const part of parts) {
    out.push(part);
  }
  return out;
};

const sseHead = { "content-type": "text/event-stream" };
const chunk = (delta: Record<string, unknown>, finish: string | null = null): string => `data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;

test("decodes_sse_deltas_and_stops_at_done", async () => {
  let seen: { auth: string | undefined; body: Record<string, unknown> } | undefined;
  await withGateway(
    (request, response, body) => {
      seen = { auth: request.headers.authorization, body: JSON.parse(body) as Record<string, unknown> };
      response.writeHead(200, sseHead);
      response.write(": keep-alive\n\n");
      response.write(chunk({ role: "assistant", content: "Hel" }));
      response.write(chunk({ content: "lo" }));
      response.write(chunk({ tool_calls: [{ index: 0, id: "call_1", function: { name: "lookup", arguments: '{"q":' } }] }));
      response.write(chunk({ tool_calls: [{ index: 0, function: { arguments: '"x"}' } }] }, "tool_calls"));
      response.write("data: [DONE]\n\n");
      response.write(chunk({ content: "AFTER DONE" }));
      response.end();
    },
    async (config) => {
      const parts = await collect(
        streamChat({
          config,
          model: "m",
          messages: [{ role: "user", content: "hi" }],
          tools: [{ type: "function", function: { name: "lookup" } }],
          reasoningEffort: "low",
          signal: new AbortController().signal,
        }),
      );
      assert.deepEqual(parts, [
        { kind: "text", value: "Hel" },
        { kind: "text", value: "lo" },
        { kind: "tool_call", callId: "call_1", name: "lookup", input: { q: "x" } },
      ]);
    },
  );
  assert.equal(seen?.auth, "Bearer sk-test-key");
  assert.equal(seen?.body.stream, true);
  assert.equal(seen?.body.reasoning_effort, "low");
  assert.equal(seen?.body.tool_choice, "auto");
});

test("surfaces_http_errors_without_the_key", async () => {
  await withGateway(
    (_request, response) => {
      response.writeHead(401, { "content-type": "application/json" });
      response.end('{"error":{"message":"bad key"}}');
    },
    async (config) => {
      await assert.rejects(
        collect(streamChat({ config, model: "m", messages: [], signal: new AbortController().signal })),
        (error: unknown) => error instanceof GatewayHttpError && error.status === 401 && error.message.includes("bad key") && !error.message.includes(config.apiKey),
      );
    },
  );
});

test("cancellation_aborts_the_request", async () => {
  const closed = Promise.withResolvers<void>();
  await withGateway(
    (request, response) => {
      request.on("close", () => closed.resolve());
      response.on("close", () => closed.resolve());
      response.writeHead(200, sseHead);
      response.write(chunk({ content: "first" }));
    },
    async (config) => {
      const controller = new AbortController();
      const received: ChatPart[] = [];
      const run = (async () => {
        for await (const part of streamChat({ config, model: "m", messages: [], signal: controller.signal })) {
          received.push(part);
          controller.abort();
        }
      })();
      await assert.rejects(run, (error: unknown) => error instanceof Error && error.name === "AbortError");
      assert.deepEqual(received, [{ kind: "text", value: "first" }]);
      await closed.promise;
    },
  );
});

test("converts_tool_calls_and_results_to_openai_messages", () => {
  const wire = toWireMessages([
    { role: 1, content: [{ value: "weather?" }] },
    { role: 2, content: [{ value: "checking" }, { callId: "c1", name: "weather", input: { city: "Oslo" } }] },
    { role: 1, content: [{ callId: "c1", content: [{ value: "rain" }] }] },
  ]);
  assert.deepEqual(wire, [
    { role: "user", content: "weather?" },
    { role: "assistant", content: "checking", tool_calls: [{ id: "c1", type: "function", function: { name: "weather", arguments: '{"city":"Oslo"}' } }] },
    { role: "tool", tool_call_id: "c1", content: "rain" },
  ]);
});
