import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { NavLink } from 'react-router-dom';

import { useMe } from '../auth/AuthProvider';
import { getFullUiConfig } from '../pages/custom/uiConfig';
import { visiblePages } from '../routes';

/** Pages that exist only while the gateway's console feature flag of that name is on (OD-14). */
const FLAGGED: ReadonlyMap<string, string> = new Map([
  ['telemetry', 'telemetry'],
  ['moyai', 'moyai'],
]);

/** Navigation lists the pages whose permissions the caller holds. */
export function Nav() {
  const { t } = useTranslation();
  const { can } = useMe();
  const [flags, setFlags] = useState<Record<string, boolean>>({});

  useEffect(() => {
    getFullUiConfig()
      .then((reply) => setFlags(reply.data.features ?? {}))
      .catch(() => undefined);
  }, []);

  return (
    <nav aria-label={t('shell.navigation')}>
      <ul>
        {visiblePages(can)
          .filter((page) => {
            const flag = FLAGGED.get(page.id);
            return flag === undefined || flags[flag] === true;
          })
          .map((page) => (
            <li key={page.id}>
              <NavLink to={page.path}>{t(`nav.${page.id}`)}</NavLink>
            </li>
          ))}
      </ul>
    </nav>
  );
}
