import { createServer } from 'node:http';
import type { IncomingMessage, Server, ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';

import { runtime } from '../api/request';
import type { Seed } from './gateway';

export interface Seen {
  method: string;
  url: string;
  authorization: string | undefined;
  cookie: string | undefined;
  mcpServers: string | undefined;
  body:
    | {
        model?: string;
        stream?: boolean;
        messages?: { role: string; content: unknown; tool_call_id?: string }[];
        tools?: { function: { name: string } }[];
        name?: string;
        arguments?: unknown;
      }
    | undefined;
}

/** What the model answers a non-streamed request with: text, or the tool calls it asks for. */
export interface ModelReply {
  content?: string;
  tool_calls?: { id: string; type: 'function'; function: { name: string; arguments: string } }[];
}

/** A stand-in for the model behind the data plane: it lists models, streams what it is told to
 * say, and records what reaches it. The gateway under test stays real; only this is scripted. */
export class FakeModel {
  readonly seen: Seen[] = [];
  readonly says: string[] = [];
  /** The answers to non-streamed requests, in order. */
  readonly replies: ModelReply[] = [];
  /** The tools `/mcp-rest/tools/list` offers, and what a call of each answers. */
  tools: { name: string; description: string; inputSchema: object }[] = [];
  toolAnswer = (name: string) => `result of ${name}`;
  models = ['model-a', 'model-b'];
  url = '';
  private server: Server | undefined;

  async start(): Promise<void> {
    this.server = createServer((req, res) => void this.handle(req, res));
    await new Promise<void>((done) => this.server?.listen(0, '127.0.0.1', done));
    this.url = `http://127.0.0.1:${(this.server?.address() as AddressInfo).port}`;
  }

  async stop(): Promise<void> {
    await new Promise<void>((done) => this.server?.close(() => done()));
  }

  private async handle(req: IncomingMessage, res: ServerResponse) {
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(chunk as Buffer);
    const text = Buffer.concat(chunks).toString('utf8');
    this.seen.push({
      method: req.method ?? '',
      url: req.url ?? '',
      authorization: req.headers.authorization,
      cookie: req.headers.cookie,
      mcpServers: req.headers['x-mcp-servers'] as string | undefined,
      body: text === '' ? undefined : (JSON.parse(text) as Seen['body']),
    });
    res.setHeader('access-control-allow-origin', '*');
    res.setHeader('access-control-allow-headers', '*');
    if (req.method === 'OPTIONS') {
      res.statusCode = 204;
      res.end();
      return;
    }
    const last = this.seen[this.seen.length - 1];
    if (req.url?.startsWith('/mcp-rest/tools/list')) {
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify({ tools: this.tools }));
      return;
    }
    if (req.url === '/mcp-rest/tools/call') {
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify({ content: [{ type: 'text', text: this.toolAnswer(last?.body?.name ?? '') }] }));
      return;
    }
    if (req.url === '/v1/chat/completions' && last?.body?.stream === false) {
      res.setHeader('content-type', 'application/json');
      const message = this.replies.shift() ?? { content: 'ok' };
      res.end(JSON.stringify({ choices: [{ message: { role: 'assistant', ...message } }] }));
      return;
    }
    if (req.url === '/v1/models') {
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify({ data: this.models.map((id) => ({ id })) }));
      return;
    }
    const answer = this.says.shift() ?? 'ok';
    // A compliance check answers one JSON report (design 8.23.22), never a stream.
    if (req.url?.startsWith('/compliance/')) {
      res.setHeader('content-type', 'application/json');
      const regulation = req.url.slice('/compliance/'.length);
      res.end(JSON.stringify({ compliant: true, regulation, checks: [{ check_name: 'stand_in', article: '', passed: true, detail: answer }] }));
      return;
    }
    res.setHeader('content-type', 'text/event-stream');
    for (const piece of answer.split(' ')) {
      res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: `${piece} ` } }] })}\n\n`);
    }
    res.write('data: [DONE]\n\n');
    res.end();
  }

  completions(): Seen[] {
    return this.seen.filter((entry) => entry.url === '/v1/chat/completions');
  }
}

/** Names the fake model as the data plane in `/ui/v1/config`; every other call is the live one. */
export function wireModel(model: FakeModel, gateway: Seed): void {
  const live = runtime.fetch;
  runtime.fetch = async (input, init) => {
    const url = String(input);
    if (url === `${gateway.base_url}/ui/v1/config`) {
      const resp = await live(input, init);
      const config = (await resp.json()) as object;
      return new Response(JSON.stringify({ ...config, data_plane_base_url: model.url }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    }
    if (url.startsWith(model.url)) return globalThis.fetch(input, init);
    return live(input, init);
  };
}
