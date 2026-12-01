import { useId, useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { ApiError } from '../../api/errors';
import { request } from '../../api/request';
import { useMe } from '../../auth/AuthProvider';
import { Text } from '../../components/Text';
import { Failure } from './Failure';
import type { IntegrationFormPanel } from './types';
import { useLoad } from './useLoad';

interface Property {
  type?: string;
  enum?: string[];
  items?: { type?: string };
}

interface Schema {
  properties?: Record<string, Property>;
  required?: string[];
}

interface Kind {
  id: string;
  family?: string;
  license_feature?: string | null;
  schema?: Schema;
}

const SCOPES = ['global', 'org', 'team', 'key'] as const;
const SCOPED_FEATURE = 'scoped_callbacks';

/** The config object the schema's fields make: each value typed as the schema says. A value the
 * schema types and the text does not fit is left for the gateway to refuse, with the field path. */
function configOf(schema: Schema, values: Record<string, string>): Record<string, unknown> {
  const config: Record<string, unknown> = {};
  for (const [name, property] of Object.entries(schema.properties ?? {})) {
    const raw = values[name] ?? '';
    if (property.type === 'boolean') {
      if (raw !== '') config[name] = raw === 'true';
      continue;
    }
    if (raw.trim() === '') continue;
    switch (property.type) {
      case 'integer':
      case 'number':
        config[name] = Number(raw);
        break;
      case 'array':
        config[name] = raw
          .split(',')
          .map((item) => item.trim())
          .filter((item) => item !== '');
        break;
      case 'object':
        try {
          config[name] = JSON.parse(raw) as unknown;
        } catch {
          config[name] = raw;
        }
        break;
      default:
        config[name] = raw;
    }
  }
  return config;
}

function refuses(path: string | undefined, name: string): boolean {
  if (path === undefined) return false;
  const bare = path.replace(/^config\./, '');
  return bare === name || bare.startsWith(`${name}.`) || bare.startsWith(`${name}[`);
}

function SchemaField({
  name,
  property,
  required,
  value,
  invalid,
  onChange,
}: {
  name: string;
  property: Property;
  required: boolean;
  value: string;
  invalid: boolean;
  onChange: (value: string) => void;
}) {
  const id = useId();
  const common = { id, 'aria-invalid': invalid, required };
  let input;
  if (property.enum !== undefined) {
    input = (
      <select {...common} value={value} onChange={(event) => onChange(event.target.value)}>
        <option value="" />
        {property.enum.map((choice) => (
          <option key={choice} value={choice}>
            {choice}
          </option>
        ))}
      </select>
    );
  } else if (property.type === 'boolean') {
    input = (
      <input
        {...common}
        type="checkbox"
        checked={value === 'true'}
        onChange={(event) => onChange(event.target.checked ? 'true' : 'false')}
      />
    );
  } else if (property.type === 'object') {
    input = <textarea {...common} value={value} onChange={(event) => onChange(event.target.value)} />;
  } else {
    input = (
      <input
        {...common}
        type={property.type === 'integer' || property.type === 'number' ? 'number' : 'text'}
        value={value}
        onChange={(event) => onChange(event.target.value)}
      />
    );
  }
  return (
    <div>
      <label htmlFor={id}>
        <Text>{name}</Text>
      </label>
      {input}
    </div>
  );
}

/** Creates a destination of a kind the gateway lists: the form's fields are the kind's own
 * schema, so the page never names a field the gateway did not declare. Kinds and scopes the
 * license does not grant are not offered; a 422 shows the path of the field it refused. */
export function IntegrationForm({ panel }: { panel: IntegrationFormPanel }) {
  const { t } = useTranslation();
  const { can, licensed } = useMe();
  const kindsId = useId();
  const nameId = useId();
  const scopeId = useId();
  const scopeValueId = useId();
  const credentialId = useId();
  const { state } = useLoad(
    async (signal) => (await request<{ data: Kind[] }>('GET', '/admin/v1/integration-kinds', { signal })).data.data,
    'integration-kinds',
  );
  const [kind, setKind] = useState('');
  const [name, setName] = useState('');
  const [scope, setScope] = useState<(typeof SCOPES)[number]>('global');
  const [scopeValue, setScopeValue] = useState('');
  const [credential, setCredential] = useState('');
  const [values, setValues] = useState<Record<string, string>>({});
  const [failure, setFailure] = useState<unknown>(undefined);
  const [created, setCreated] = useState(false);

  if (panel.needs !== undefined && !can(panel.needs)) return null;
  if (state.status === 'loading') return <p role="status">{t('shell.loading')}</p>;
  if (state.status === 'error') return <Failure error={state.error} />;

  const offered = state.data.filter(
    (candidate) => candidate.license_feature === null || candidate.license_feature === undefined || licensed(candidate.license_feature),
  );
  const chosen = offered.find((candidate) => candidate.id === kind);
  const scopeAllowed = scope === 'global' || licensed(SCOPED_FEATURE);
  const fieldPath = failure instanceof ApiError ? failure.field : undefined;

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (chosen === undefined || !scopeAllowed) return;
    setFailure(undefined);
    setCreated(false);
    const scopeBody =
      scope === 'global' ? { type: 'global' } : { type: scope, [`${scope}_id`]: scopeValue };
    const body: Record<string, unknown> = {
      scope: scopeBody,
      kind: chosen.id,
      name,
      config: configOf(chosen.schema ?? {}, values),
    };
    if (credential.trim() !== '') body['credential_id'] = credential.trim();
    try {
      await request('POST', '/admin/v1/integrations', { body, idempotencyKey: crypto.randomUUID() });
      setCreated(true);
      setValues({});
      setName('');
    } catch (error) {
      setFailure(error);
    }
  }

  return (
    <form noValidate onSubmit={(event) => void submit(event)} aria-label={t('actions.create')}>
      <div>
        <label htmlFor={kindsId}>{t('fields.kind')}</label>
        <select id={kindsId} value={kind} onChange={(event) => { setKind(event.target.value); setValues({}); }} required>
          <option value="" />
          {offered.map((candidate) => (
            <option key={candidate.id} value={candidate.id}>
              {candidate.id}
            </option>
          ))}
        </select>
      </div>
      <div>
        <label htmlFor={nameId}>{t('fields.name')}</label>
        <input id={nameId} value={name} onChange={(event) => setName(event.target.value)} required />
      </div>
      <div>
        <label htmlFor={scopeId}>{t('fields.scope_type')}</label>
        <select id={scopeId} value={scope} onChange={(event) => setScope(event.target.value as (typeof SCOPES)[number])}>
          {SCOPES.filter((choice) => choice === 'global' || licensed(SCOPED_FEATURE)).map((choice) => (
            <option key={choice} value={choice}>
              {choice}
            </option>
          ))}
        </select>
      </div>
      {scope === 'global' ? null : (
        <div>
          <label htmlFor={scopeValueId}>{t('fields.scope_id')}</label>
          <input id={scopeValueId} value={scopeValue} onChange={(event) => setScopeValue(event.target.value)} required />
        </div>
      )}
      {licensed(SCOPED_FEATURE) ? null : (
        <p data-gated={SCOPED_FEATURE}>{t('kit.licenseLocked', { feature: SCOPED_FEATURE })}</p>
      )}
      <div>
        <label htmlFor={credentialId}>{t('fields.credential_id')}</label>
        <input id={credentialId} value={credential} onChange={(event) => setCredential(event.target.value)} />
      </div>
      {chosen === undefined
        ? null
        : Object.entries(chosen.schema?.properties ?? {}).map(([property, definition]) => (
            <SchemaField
              key={property}
              name={property}
              property={definition}
              required={chosen.schema?.required?.includes(property) ?? false}
              value={values[property] ?? ''}
              invalid={refuses(fieldPath, property)}
              onChange={(value) => setValues((held) => ({ ...held, [property]: value }))}
            />
          ))}
      <button type="submit">{t('actions.create')}</button>
      {fieldPath === undefined ? null : (
        <p role="alert" data-field-path={fieldPath}>
          {t('kit.refusedField', { path: fieldPath })}
        </p>
      )}
      {failure === undefined || fieldPath !== undefined ? null : <Failure error={failure} />}
      {created ? <p role="status">{t('kit.created')}</p> : null}
    </form>
  );
}
