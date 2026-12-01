import { useCallback, useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { getUiConfig, issuePlaygroundKey, listModels } from '../api/client';
import { Text } from '../components/Text';
import { useMe } from '../auth/AuthProvider';
import { AgentSession } from './agent';
import type { PendingChange } from './agent';
import { resultText } from './toolResults';
import { useDisableAria } from './useDisableAria';

const FEATURE = 'console_admin_assistant';
const RENEW_BEFORE_MS = 60_000;
const SYSTEM_PROMPT =
  'You are the administration assistant of an LLM gateway console. Answer from the tools; never invent figures.';

interface Line {
  id: number;
  who: 'user' | 'assistant' | 'note';
  text: string;
}

/** The short-lived key lives only in this object, in memory: never in storage, never in a cookie. */
export class KeyHolder {
  private key: { secret: string; expiresAt: number } | undefined;

  constructor(private readonly team: string) {}

  async current(): Promise<string> {
    if (this.key !== undefined && this.key.expiresAt - Date.now() > RENEW_BEFORE_MS) {
      return this.key.secret;
    }
    const { data } = await issuePlaygroundKey(this.team);
    this.key = { secret: data.secret, expiresAt: Date.parse(data.expires_at) };
    return data.secret;
  }
}

export function firstTeam(grants: { scope: { type: string; id?: string } }[]): string | undefined {
  for (const grant of grants) {
    if (grant.scope.type === 'team' && grant.scope.id !== undefined) return grant.scope.id;
  }
  return undefined;
}

export function Aria() {
  const { t } = useTranslation();
  const { me, licensed } = useMe();
  const user = me?.user_id ?? 'anonymous';
  const [disabled, setDisabled] = useDisableAria(user);
  const [open, setOpen] = useState(false);
  const [models, setModels] = useState<string[]>([]);
  const [model, setModel] = useState('');
  const [lines, setLines] = useState<Line[]>([]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [change, setChange] = useState<PendingChange | undefined>(undefined);
  const session = useRef<AgentSession | undefined>(undefined);
  const holder = useRef<KeyHolder | undefined>(undefined);
  const dataPlane = useRef<string>('');
  const nextId = useRef(0);
  const team = me === undefined ? undefined : firstTeam(me.grants);
  const allowWrites = licensed(FEATURE);

  const note = useCallback((who: Line['who'], text: string) => {
    nextId.current += 1;
    setLines((current) => [...current, { id: nextId.current, who, text }]);
  }, []);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'j') {
        event.preventDefault();
        setOpen((value) => !value);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  useEffect(() => {
    if (!open || disabled || team === undefined || models.length > 0) return undefined;
    const controller = new AbortController();
    holder.current ??= new KeyHolder(team);
    void (async () => {
      try {
        const config = await getUiConfig();
        dataPlane.current = config.data.data_plane_base_url;
        const key = await holder.current?.current();
        if (key === undefined) return;
        const reply = await listModels(dataPlane.current, key, controller.signal);
        const ids = reply.data.data.map((entry) => entry.id);
        setModels(ids);
        setModel((current) => (current === '' ? (ids[0] ?? '') : current));
      } catch {
        note('note', t('aria.unreachable'));
      }
    })();
    return () => controller.abort();
  }, [open, disabled, team, models.length, note, t]);

  useEffect(() => {
    session.current = undefined;
  }, [model, allowWrites]);

  async function handle(step: Promise<Awaited<ReturnType<AgentSession['send']>>>) {
    setBusy(true);
    try {
      const result = await step;
      if (result.type === 'answer') {
        note('assistant', result.text);
        setChange(undefined);
      } else {
        setChange(result.change);
      }
    } catch {
      note('note', t('aria.unreachable'));
    } finally {
      setBusy(false);
    }
  }

  function ask(event: FormEvent) {
    event.preventDefault();
    const text = input.trim();
    const keys = holder.current;
    if (text === '' || model === '' || keys === undefined) return;
    session.current ??= new AgentSession({
      dataPlaneBase: dataPlane.current,
      playgroundKey: () => keys.current(),
      model,
      allowWrites,
      systemPrompt: SYSTEM_PROMPT,
      onOutcome: (outcome) =>
        note('note', outcome.ok ? t('aria.done') : t('aria.failed', { message: outcome.message })),
    });
    note('user', text);
    setInput('');
    void handle(session.current.send(text));
  }

  async function answerCard(approved: boolean) {
    const current = session.current;
    if (current === undefined || change === undefined) return;
    setChange(undefined);
    if (!approved) note('note', t('aria.cancelled'));
    await handle(current.resolve(approved));
  }

  if (disabled) {
    return (
      <button type="button" onClick={() => setDisabled(false)}>
        {t('aria.enable')}
      </button>
    );
  }
  if (!open) {
    return (
      <button type="button" aria-label={t('aria.open')} onClick={() => setOpen(true)}>
        {t('aria.title')}
      </button>
    );
  }
  return (
    <aside aria-label={t('aria.title')}>
      <h2>{t('aria.title')}</h2>
      {allowWrites ? null : <p>{t('aria.readOnly')}</p>}
      {team === undefined ? <p role="alert">{t('aria.noTeam')}</p> : null}
      {models.length === 0 && team !== undefined ? null : (
        <label>
          {t('aria.model')}
          <select value={model} onChange={(event) => setModel(event.target.value)}>
            {models.map((id) => (
              <option key={id} value={id}>
                {id}
              </option>
            ))}
          </select>
        </label>
      )}
      <ol aria-live="polite">
        {lines.map((line) => (
          <li key={line.id} data-who={line.who}>
            <Text>{line.text}</Text>
          </li>
        ))}
      </ol>
      {change === undefined ? null : (
        <section role="group" aria-label={t('aria.confirmTitle')}>
          <h3>{t('aria.confirmTitle')}</h3>
          <p>
            <Text>{change.name}</Text>
          </p>
          <pre>
            <Text>{resultText(change.args)}</Text>
          </pre>
          <button type="button" onClick={() => void answerCard(false)}>
            {t('aria.cancel')}
          </button>
          <button type="button" onClick={() => void answerCard(true)}>
            {t('aria.confirm')}
          </button>
        </section>
      )}
      <form onSubmit={ask}>
        <label>
          {t('aria.input')}
          <input value={input} onChange={(event) => setInput(event.target.value)} />
        </label>
        <button type="submit" disabled={busy || model === '' || change !== undefined}>
          {busy ? t('aria.thinking') : t('aria.send')}
        </button>
      </form>
      <button type="button" onClick={() => setOpen(false)}>
        {t('aria.close')}
      </button>
      <button type="button" onClick={() => setDisabled(true)}>
        {t('aria.disable')}
      </button>
    </aside>
  );
}
