import { useId, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { getUiConfig, listModels } from '../../api/client';
import { ApiError, toApiError } from '../../api/errors';
import { runtime } from '../../api/request';
import { KeyHolder, firstTeam } from '../../aria/Aria';
import { useMe } from '../../auth/AuthProvider';
import { Text } from '../../components/Text';
import { Failure } from '../kit/Failure';
import { useLoad } from '../kit/useLoad';

/** What the inference pages talk to: the model ids the caller may call and a way to call the data
 * plane with the caller's short-lived playground key. The key lives in a closure of this hook, in
 * memory; it is in no storage, no cookie, no URL, and the call never carries the session cookie. */
export interface Playground {
  models: string[];
  call: (path: string, body: unknown, signal?: AbortSignal) => Promise<Response>;
  /** The tools of the MCP servers named, through `GET /mcp-rest/tools/list`; `x-mcp-servers`
   * only narrows what the key may reach. */
  mcpTools: (servers: readonly string[], signal?: AbortSignal) => Promise<McpTool[]>;
  /** One tool call through `POST /mcp-rest/tools/call`, narrowed to the servers named. */
  mcpCall: (
    servers: readonly string[],
    name: string,
    args: Record<string, unknown>,
    signal?: AbortSignal,
  ) => Promise<McpToolResult>;
  /** A realtime session with `model` over `/v1/realtime`. A browser WebSocket cannot set headers,
   * so the key travels as the `openai-insecure-api-key.` subprotocol token the gateway reads (and
   * never forwards upstream); it is in no URL. */
  realtime: (model: string) => Promise<WebSocket>;
}

/** The subprotocol token prefix that carries the key of a WebSocket upgrade. */
const KEY_SUBPROTOCOL = 'openai-insecure-api-key.';

/** The WebSocket URL of a data-plane path: the data plane base (or this origin when it is empty)
 * with `ws:` or `wss:` for `http:` or `https:`. */
export function socketUrl(base: string, path: string, query: Readonly<Record<string, string>>): string {
  const url = new URL(`${base}${path}`, window.location.href);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  for (const [name, value] of Object.entries(query)) url.searchParams.set(name, value);
  return url.toString();
}

export interface McpTool {
  name: string;
  description?: string;
  inputSchema?: unknown;
}

/** The MCP `CallToolResult` of a tool. */
export interface McpToolResult {
  content: { type: string; text?: string }[];
  isError?: boolean;
}

/** How many times one message may go back to the model with tool results before it is stopped. */
const MAX_TOOL_ROUNDS = 8;
const MAX_TOOL_PAGES = 20;

interface ToolCall {
  id: string;
  function: { name: string; arguments: string };
}

type WireMessage = { role: string; content: unknown; tool_calls?: ToolCall[]; tool_call_id?: string };

/** What a tool returned, as the text the model and the transcript get: its text blocks, and the
 * JSON of any other block. */
export function toolText(result: McpToolResult): string {
  return result.content
    .map((block) => (block.type === 'text' && block.text !== undefined ? block.text : JSON.stringify(block)))
    .join('\n');
}

export function usePlayground() {
  const { me } = useMe();
  const team = me === undefined ? undefined : firstTeam(me.grants);
  const holder = useRef<KeyHolder | undefined>(undefined);
  return useLoad<Playground>(async (signal) => {
    if (team === undefined) throw new Error('the caller has no team to mint a playground key for');
    holder.current ??= new KeyHolder(team);
    const keys = holder.current;
    const base = (await getUiConfig()).data.data_plane_base_url;
    const first = await keys.current();
    const listed = await listModels(base, first, signal);
    const send = async (
      method: string,
      path: string,
      body: unknown,
      extra: Record<string, string>,
      abort?: AbortSignal,
    ) => {
      const secret = await keys.current();
      const headers: Record<string, string> = {
        authorization: `Bearer ${secret}`,
        accept: 'application/json, text/event-stream',
        ...extra,
      };
      const init: RequestInit = { method, headers, credentials: 'omit' };
      if (body !== undefined) {
        headers['content-type'] = 'application/json';
        init.body = JSON.stringify(body);
      }
      if (abort !== undefined) init.signal = abort;
      const resp = await runtime.fetch(`${base}${path}`, init);
      if (!resp.ok) throw await toApiError(resp);
      return resp;
    };
    const narrow = (servers: readonly string[]) => ({ 'x-mcp-servers': servers.join(',') });
    return {
      models: listed.data.data.map((model) => model.id),
      call: (path, body, abort) => send('POST', path, body, {}, abort),
      mcpTools: async (servers, abort) => {
        const tools: McpTool[] = [];
        let cursor: string | undefined;
        for (let page = 0; page < MAX_TOOL_PAGES; page++) {
          const query = cursor === undefined ? '' : `?cursor=${encodeURIComponent(cursor)}`;
          const resp = await send('GET', `/mcp-rest/tools/list${query}`, undefined, narrow(servers), abort);
          const listing = (await resp.json()) as { tools: McpTool[]; nextCursor?: string };
          tools.push(...listing.tools);
          cursor = listing.nextCursor;
          if (cursor === undefined) return tools;
        }
        throw new Error('the tool list has more pages than the console reads');
      },
      mcpCall: async (servers, name, args, abort) => {
        const resp = await send('POST', '/mcp-rest/tools/call', { name, arguments: args }, narrow(servers), abort);
        return (await resp.json()) as McpToolResult;
      },
      realtime: async (model) => {
        const secret = await keys.current();
        return new WebSocket(socketUrl(base, '/v1/realtime', { model }), ['realtime', `${KEY_SUBPROTOCOL}${secret}`]);
      },
    };
  }, team ?? 'no-team');
}

interface Turn {
  id: number;
  role: 'user' | 'assistant' | 'tool';
  text: string;
}

/** The text deltas of an OpenAI-style event stream, as they arrive. */
export async function* streamDeltas(resp: Response): AsyncGenerator<string> {
  if (resp.body === null) return;
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let pending = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    pending += decoder.decode(value, { stream: true });
    const lines = pending.split('\n');
    pending = lines.pop() ?? '';
    for (const line of lines) {
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (data === '' || data === '[DONE]') continue;
      const parsed = JSON.parse(data) as { choices?: { delta?: { content?: unknown } }[] };
      const piece = parsed.choices?.[0]?.delta?.content;
      if (typeof piece === 'string') yield piece;
    }
  }
}

function dataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error ?? new Error('unreadable file'));
    reader.readAsDataURL(file);
  });
}

async function runTool(pg: Playground, servers: readonly string[], call: ToolCall): Promise<string> {
  let args: unknown;
  try {
    args = JSON.parse(call.function.arguments === '' ? '{}' : call.function.arguments);
  } catch {
    return 'the tool arguments are not valid JSON';
  }
  if (typeof args !== 'object' || args === null || Array.isArray(args)) {
    return 'the tool arguments are not a JSON object';
  }
  try {
    return toolText(await pg.mcpCall(servers, call.function.name, args as Record<string, unknown>));
  } catch (error) {
    return error instanceof ApiError ? `${error.code}: ${error.message}` : 'the tool call failed';
  }
}

/** One message answered with the tools of the attached servers: the model's tool calls go to the
 * gateway's tool route and their results go back to the model, until it answers in text. */
async function answerWithTools(
  pg: Playground,
  model: string,
  servers: readonly string[],
  tools: readonly McpTool[],
  messages: WireMessage[],
  onTool: (name: string, text: string) => void,
): Promise<string> {
  const specs = tools.map((tool) => ({
    type: 'function',
    function: { name: tool.name, description: tool.description, parameters: tool.inputSchema ?? { type: 'object' } },
  }));
  for (let round = 0; round < MAX_TOOL_ROUNDS; round++) {
    const resp = await pg.call('/v1/chat/completions', { model, messages, tools: specs, stream: false });
    const body = (await resp.json()) as {
      choices?: { message?: { content?: unknown; tool_calls?: ToolCall[] } }[];
    };
    const message = body.choices?.[0]?.message;
    const calls = message?.tool_calls ?? [];
    if (calls.length === 0) return typeof message?.content === 'string' ? message.content : '';
    messages.push({ role: 'assistant', content: message?.content ?? null, tool_calls: calls });
    for (const call of calls) {
      const text = await runTool(pg, servers, call);
      onTool(call.function.name, text);
      messages.push({ role: 'tool', tool_call_id: call.id, content: text });
    }
  }
  throw new Error('the model kept asking for tools');
}

/** One conversation: a model, the turns so far, an optional image, a streamed answer. With MCP
 * servers attached, the answer is not streamed: it comes after the tool calls. */
export function ChatPane({
  pg,
  label,
  mcpServers = [],
}: {
  pg: Playground;
  label: string;
  mcpServers?: readonly string[];
}) {
  const { t } = useTranslation();
  const modelId = useId();
  const inputId = useId();
  const fileId = useId();
  const [model, setModel] = useState(pg.models[0] ?? '');
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState('');
  const [image, setImage] = useState<File | undefined>(undefined);
  const [failure, setFailure] = useState<unknown>(undefined);
  const [busy, setBusy] = useState(false);
  const next = useRef(0);

  async function send(event: FormEvent) {
    event.preventDefault();
    if (input.trim() === '' || model === '') return;
    setFailure(undefined);
    setBusy(true);
    const asked = input;
    const attached = image === undefined ? undefined : await dataUrl(image);
    const mine: Turn = { id: next.current++, role: 'user', text: asked };
    const answer: Turn = { id: next.current++, role: 'assistant', text: '' };
    let shown = [...turns, mine];
    const history = shown.filter((turn) => turn.role !== 'tool');
    setTurns([...shown, answer]);
    setInput('');
    setImage(undefined);
    const content =
      attached === undefined
        ? asked
        : [
            { type: 'text', text: asked },
            { type: 'image_url', image_url: { url: attached } },
          ];
    const messages: WireMessage[] = history.map((turn) =>
      turn.id === mine.id ? { role: turn.role, content } : { role: turn.role, content: turn.text },
    );
    try {
      const tools = mcpServers.length === 0 ? [] : await pg.mcpTools(mcpServers);
      if (tools.length > 0) {
        const said = await answerWithTools(pg, model, mcpServers, tools, messages, (name, text) => {
          shown = [...shown, { id: next.current++, role: 'tool', text: `${name}: ${text}` }];
          setTurns([...shown, answer]);
        });
        setTurns([...shown, { ...answer, text: said }]);
        return;
      }
      const resp = await pg.call('/v1/chat/completions', { model, messages, stream: true });
      let said = '';
      for await (const piece of streamDeltas(resp)) {
        said += piece;
        setTurns([...shown, { ...answer, text: said }]);
      }
    } catch (error) {
      setFailure(error);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div role="group" aria-label={label}>
      <label htmlFor={modelId}>{t('fields.model')}</label>
      <select id={modelId} value={model} onChange={(event) => setModel(event.target.value)}>
        {pg.models.map((id) => (
          <option key={id} value={id}>
            {id}
          </option>
        ))}
      </select>
      <ol aria-label={t('pages.chat.transcript')}>
        {turns.map((turn) => (
          <li key={turn.id}>
            <strong>{t(`pages.chat.${turn.role}`)}</strong> <Text>{turn.text}</Text>
          </li>
        ))}
      </ol>
      <form onSubmit={(event) => void send(event)} aria-label={t('actions.send')}>
        <label htmlFor={inputId}>{t('fields.message')}</label>
        <textarea id={inputId} value={input} onChange={(event) => setInput(event.target.value)} />
        <label htmlFor={fileId}>{t('fields.attachment')}</label>
        <input
          id={fileId}
          type="file"
          accept="image/*"
          onChange={(event) => setImage(event.target.files?.[0])}
        />
        <button type="submit" disabled={busy}>
          {t('actions.send')}
        </button>
      </form>
      {failure === undefined ? null : <Failure error={failure} />}
    </div>
  );
}
