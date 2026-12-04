import { useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { request } from '../../api/request';
import { FormField } from '../../components/FormField';
import { Failure } from '../kit/Failure';

/** `POST /admin/v1/me/password`: the signed-in caller changes their own password. The new
 * password is typed twice here; the gateway checks the current one and the password policy. */
export function ChangePassword() {
  const { t } = useTranslation();
  const [current, setCurrent] = useState('');
  const [next, setNext] = useState('');
  const [again, setAgain] = useState('');
  const [mismatch, setMismatch] = useState(false);
  const [failure, setFailure] = useState<unknown>(undefined);
  const [changed, setChanged] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setFailure(undefined);
    setChanged(false);
    setMismatch(next !== again);
    if (next !== again) return;
    try {
      await request('POST', '/admin/v1/me/password', {
        body: { current_password: current, new_password: next },
      });
      setChanged(true);
      setCurrent('');
      setNext('');
      setAgain('');
    } catch (error) {
      setFailure(error);
    }
  }

  return (
    <>
      <h1>{t('nav.change-password')}</h1>
      <section aria-labelledby="change-password-change_password">
        <h2 id="change-password-change_password">{t('pages.change-password.change_password')}</h2>
        <form onSubmit={(event) => void submit(event)} aria-label={t('actions.change_password')}>
          <FormField
            label={t('fields.current_password')}
            type="password"
            autoComplete="current-password"
            value={current}
            onChange={(event) => setCurrent(event.target.value)}
            required
          />
          <FormField
            label={t('fields.new_password')}
            type="password"
            autoComplete="new-password"
            value={next}
            onChange={(event) => setNext(event.target.value)}
            required
          />
          <FormField
            label={t('fields.confirm_password')}
            type="password"
            autoComplete="new-password"
            value={again}
            onChange={(event) => setAgain(event.target.value)}
            error={mismatch ? t('pages.change-password.mismatch') : undefined}
            required
          />
          <button type="submit">{t('actions.change_password')}</button>
          {failure === undefined ? null : <Failure error={failure} />}
          {changed ? <p role="status">{t('pages.change-password.changed')}</p> : null}
        </form>
      </section>
    </>
  );
}
