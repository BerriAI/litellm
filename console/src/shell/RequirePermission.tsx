import type { ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import { useMe } from '../auth/AuthProvider';

/** Shows its children only to a caller who holds `name`. Hiding is a courtesy: the server
 * refuses the same call with 403 whatever the console shows. */
export function RequirePermission({ name, children }: { name: string; children: ReactNode }) {
  const { t } = useTranslation();
  const { can } = useMe();
  return can(name) ? children : <p role="alert">{t('shell.forbidden')}</p>;
}
