import { useTranslation } from 'react-i18next';
import { NavLink } from 'react-router-dom';

import { useMe } from '../auth/AuthProvider';
import { visiblePages } from '../routes';

/** Navigation lists the pages whose permissions the caller holds. */
export function Nav() {
  const { t } = useTranslation();
  const { can } = useMe();
  return (
    <nav aria-label={t('shell.navigation')}>
      <ul>
        {visiblePages(can).map((page) => (
          <li key={page.id}>
            <NavLink to={page.path}>{t(`nav.${page.id}`)}</NavLink>
          </li>
        ))}
      </ul>
    </nav>
  );
}
