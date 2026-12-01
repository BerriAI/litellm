import { useTranslation } from 'react-i18next';

import { ApiError } from '../../api/errors';
import { Text } from '../../components/Text';

/** A failed call, said in the console's words: refused, changed meanwhile, rate limited, or
 * whatever the gateway's own message is. */
export function Failure({ error }: { error: unknown }) {
  const { t } = useTranslation();
  if (error instanceof ApiError) {
    if (error.status === 403 && error.licenseFeature === undefined) {
      return <p role="alert">{t('shell.forbidden')}</p>;
    }
    if (error.status === 409 || error.status === 412) return <p role="alert">{t('shell.conflict')}</p>;
    if (error.status === 429) {
      return (
        <p role="alert">
          {error.retryAfterSeconds === undefined
            ? t('shell.rateLimitedNow')
            : t('shell.rateLimited', { seconds: error.retryAfterSeconds })}
        </p>
      );
    }
    return (
      <p role="alert">
        <Text>{`${error.code}: ${error.message}`}</Text>
      </p>
    );
  }
  return <p role="alert">{t('shell.failed')}</p>;
}
