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
  body: { model?: string; stream?: boolean; messages?: { role: string; content: unknown }[] } | undefined;
}

/** A stand-in for the model behind the data plane: it lists models, streams what it is told to
 * say, and records what reaches it. The gateway under test stays real; only this is scripted. */
export class FakeModel {
  readonly seen: Seen[] = [];
  readonly says: string[] = [];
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
      body: text === '' ? undefined : (JSON.parse(text) as Seen['body']),
    });
    res.setHeader('access-control-allow-origin', '*');
    if (req.url === '/v1/models') {
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify({ data: this.models.map((id) => ({ id })) }));
      return;
    }
    const answer = this.says.shift() ?? 'ok';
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
