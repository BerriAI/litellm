import { useTranslation } from 'react-i18next';

import { Text } from '../../components/Text';
import notes from './releaseNotes.json';

interface Entry {
  version: string;
  date: string;
  items: string[];
}

/** The release notes bundled with this console build: read from the build itself, never from the
 * network. A build that bundles none says so. */
export function ReleaseNotes() {
  const { t } = useTranslation();
  const entries = notes.entries as Entry[];
  if (entries.length === 0) return <p>{t('widgets.release_notes_empty')}</p>;
  return (
    <ul>
      {entries.map((entry) => (
        <li key={entry.version}>
          <strong>
            <Text>{`${entry.version} (${entry.date})`}</Text>
          </strong>
          <ul>
            {entry.items.map((item) => (
              <li key={item}>
                <Text>{item}</Text>
              </li>
            ))}
          </ul>
        </li>
      ))}
    </ul>
  );
}
