import { useId, useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { dataPlaneRequest } from '../../api/request';
import { getUiConfig, issuePlaygroundKey } from '../../api/client';
import { Text } from '../../components/Text';
import { Failure } from '../kit/Failure';

const SHOWN_CHARS = 20_000;

/** Previews the request the gateway would send upstream (credentials redacted by the gateway),
 * without sending it. The short-lived playground key is used for this one call and dropped. */
export function TransformRequest() {
  const { t } = useTranslation();
  const teamId = useId();
  const bodyId = useId();
  const [team, setTeam] = useState('');
  const [text, setText] = useState('{"model": "", "messages": [{"role": "user", "content": ""}]}');
  const [reply, setReply] = useState<string | undefined>(undefined);
  const [failure, setFailure] = useState<unknown>(undefined);
  const [invalid, setInvalid] = useState(false);

  async function preview(event: FormEvent) {
    event.preventDefault();
    setFailure(undefined);
    setReply(undefined);
    setInvalid(false);
    let body: unknown;
    try {
      body = JSON.parse(text) as unknown;
    } catch {
      setInvalid(true);
      return;
    }
    try {
      const key = await issuePlaygroundKey(team.trim());
      const config = await getUiConfig();
      const answered = await dataPlaneRequest<unknown>(
        'POST',
        `${config.data.data_plane_base_url}/v1/utils/transform_request`,
        key.data.secret,
        { body },
      );
      setReply(JSON.stringify(answered.data, null, 2).slice(0, SHOWN_CHARS));
    } catch (error) {
      setFailure(error);
    }
  }

  return (
    <form onSubmit={(event) => void preview(event)} aria-label={t('actions.preview')}>
      <label htmlFor={teamId}>{t('fields.team_id')}</label>
      <input id={teamId} type="text" required value={team} onChange={(event) => setTeam(event.target.value)} />
      <label htmlFor={bodyId}>{t('fields.body')}</label>
      <textarea id={bodyId} value={text} aria-invalid={invalid} onChange={(event) => setText(event.target.value)} />
      {invalid ? <p role="alert">{t('kit.invalidJson')}</p> : null}
      <button type="submit">{t('actions.preview')}</button>
      {failure === undefined ? null : <Failure error={failure} />}
      {reply === undefined ? null : (
        <pre>
          <Text>{reply}</Text>
        </pre>
      )}
    </form>
  );
}
