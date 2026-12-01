import { useId, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { getUiConfig, listModels } from '../../api/client';
import { toApiError } from '../../api/errors';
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
    return {
      models: listed.data.data.map((model) => model.id),
      call: async (path, body, abort) => {
        const secret = await keys.current();
        const init: RequestInit = {
          method: 'POST',
          headers: {
            authorization: `Bearer ${secret}`,
            'content-type': 'application/json',
            accept: 'application/json, text/event-stream',
          },
          credentials: 'omit',
          body: JSON.stringify(body),
        };
        if (abort !== undefined) init.signal = abort;
        const resp = await runtime.fetch(`${base}${path}`, init);
        if (!resp.ok) throw await toApiError(resp);
        return resp;
      },
    };
  }, team ?? 'no-team');
}

interface Turn {
  id: number;
  role: 'user' | 'assistant';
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

/** One conversation: a model, the turns so far, an optional image, a streamed answer. */
export function ChatPane({ pg, label }: { pg: Playground; label: string }) {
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
    const history = [...turns, mine];
    setTurns([...history, answer]);
    setInput('');
    setImage(undefined);
    const content =
      attached === undefined
        ? asked
        : [
            { type: 'text', text: asked },
            { type: 'image_url', image_url: { url: attached } },
          ];
    const messages = history.map((turn) =>
      turn.id === mine.id ? { role: turn.role, content } : { role: turn.role, content: turn.text },
    );
    try {
      const resp = await pg.call('/v1/chat/completions', { model, messages, stream: true });
      let said = '';
      for await (const piece of streamDeltas(resp)) {
        said += piece;
        setTurns([...history, { ...answer, text: said }]);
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
