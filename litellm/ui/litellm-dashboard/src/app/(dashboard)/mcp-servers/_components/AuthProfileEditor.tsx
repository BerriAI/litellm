import type { ParseKeys } from "i18next";
import React, { useId, useState } from "react";
import { useTranslation } from "react-i18next";

import {
  ACCOUNT_AUTH_TYPES as AUTH_TYPES,
  mcpAuthTypeItems,
  type AccountAuthType as AuthType,
  type AuthProfileView,
  type StoredAccounts,
} from "@/components/mcp_tools/types";
import { PasswordInput } from "@/components/shared/PasswordInput";
import { Button } from "@/components/ui/button";
import { Field, FieldError, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { TOKEN_ENDPOINT_AUTH_METHOD_OPTIONS as METHODS } from "./TokenEndpointAuthMethodField";

export type { AuthProfileView };

export type AuthProfileInput =
  | { id: string; auth_type: Exclude<AuthType, "oauth2">; authentication_token?: string }
  | {
      id: string;
      auth_type: "oauth2";
      oauth2_flow: "client_credentials";
      token_url: string;
      scopes?: string[] | null;
      client_id?: string;
      client_secret?: string;
      token_endpoint_auth_method?: string | null;
    };

/** What the admin edited. Null until the editor is touched, and then the field is sent. */
export type AccountsEdit = { list: AuthProfileInput[]; isValid: boolean } | null;

export interface AuthProfileEditorProps {
  /** As read from the server, once at mount: change `key` to start over. */
  accounts: StoredAccounts;
  /** Called only on an edit, with the whole `additional_auth` list. Never called: leave the field out. */
  onChange: (additionalAuth: AuthProfileInput[], isValid: boolean) => void;
  readOnly?: boolean;
  /** Ids whose stored secret the server said it can't decrypt. */
  unreadable?: readonly string[];
}

type Secret = "authentication_token" | "client_id" | "client_secret";
type TextName = Secret | "id" | "token_url" | "scopes";
type Method = NonNullable<AuthProfileView["token_endpoint_auth_method"]> | null;
type Row = Record<TextName, string> & { key: number; auth_type: AuthType; method: Method; stored?: AuthProfileView };
type Errors = Partial<Record<TextName, ParseKeys>>;

const BLANK = { id: "", token_url: "", scopes: "", authentication_token: "", client_id: "", client_secret: "" };
const secretsOf = (authType: AuthType): Secret[] =>
  authType === "oauth2" ? ["client_id", "client_secret"] : ["authentication_token"];

// The server keeps an omitted secret only while the auth type and token URL stay as stored.
const whySecretNeeded = ({ stored, ...row }: Row, unreadable: readonly string[]): ParseKeys | undefined => {
  if (!stored) return "mcpServers.authProfileEditor.errors.required";
  const moved = row.auth_type === "oauth2" && row.token_url !== (stored.token_url ?? "");
  if (moved || row.auth_type !== stored.auth_type) return "mcpServers.authProfileEditor.errors.retype";
  return unreadable.includes(stored.id) ? "mcpServers.authProfileEditor.errors.unreadable" : undefined;
};

const isTokenUrl = (value: string): boolean => {
  // A host straight after the slashes, with no user info, as the server requires.
  if (!/^https?:\/\/[^/?#\s\\@]+([/?][^\s#\\]*)?$/i.test(value) || !URL.canParse(value)) return false;
  return new URL(value).port !== "0";
};

const idError = ({ id, key }: Row, rows: readonly Row[]): ParseKeys | undefined => {
  if (!id) return "mcpServers.authProfileEditor.errors.required";
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(id)) return "mcpServers.authProfileEditor.errors.idFormat";
  if (id.toLowerCase() === "default") return "mcpServers.authProfileEditor.errors.idReserved";
  const repeated = rows.some((other) => other.key !== key && other.id.toLowerCase() === id.toLowerCase());
  return repeated ? "mcpServers.authProfileEditor.errors.idRepeated" : undefined;
};

const errorsOf = (row: Row, rows: readonly Row[], unreadable: readonly string[]): Errors => {
  const needed = whySecretNeeded(row, unreadable);
  const badUrl = row.auth_type === "oauth2" && !isTokenUrl(row.token_url);
  return {
    id: idError(row, rows),
    token_url: badUrl ? "mcpServers.authProfileEditor.errors.tokenUrl" : undefined,
    ...Object.fromEntries(secretsOf(row.auth_type).map((name) => [name, row[name] ? undefined : needed])),
  };
};

const toInput = (row: Row): AuthProfileInput => {
  const { id, auth_type, token_url, stored, method } = row;
  const typed = Object.fromEntries(secretsOf(auth_type).flatMap((name) => (row[name] ? [[name, row[name]]] : [])));
  if (auth_type !== "oauth2") return { id, auth_type, ...typed };
  const scopes = row.scopes.split(/\s+/).filter(Boolean);
  const oauth = { id, auth_type, oauth2_flow: "client_credentials" as const, token_url, ...typed };
  // The server keeps a setting left out, by account id: an added row sends null, so a reused id inherits nothing.
  const addsScopes = !stored || scopes.length > 0 || !!stored.scopes?.length;
  const addsMethod = !stored || method || stored.token_endpoint_auth_method;
  return {
    ...oauth,
    ...(addsScopes && { scopes: scopes.length ? scopes : null }),
    ...(addsMethod && { token_endpoint_auth_method: method }),
  };
};

type Control = { id: string; "aria-invalid": boolean; "aria-describedby"?: string };
type AccountFieldProps = { label: string; error?: ParseKeys; children: (c: Control) => React.ReactNode };

const AccountField: React.FC<AccountFieldProps> = ({ label, error, children }) => {
  const { t } = useTranslation();
  const id = useId();
  const errorId = error ? `${id}-error` : undefined;
  return (
    <Field data-invalid={!!error}>
      <FieldLabel htmlFor={id}>{label}</FieldLabel>
      {children({ id, "aria-invalid": !!error, "aria-describedby": errorId })}
      {error && <FieldError id={errorId}>{t(error)}</FieldError>}
    </Field>
  );
};

/** Edits an MCP server's named accounts. Stored secrets are never shown, and are sent only when typed again. */
const AuthProfileEditor: React.FC<AuthProfileEditorProps> = ({ accounts, onChange, readOnly, unreadable = [] }) => {
  const { t } = useTranslation();
  const [rows, setRows] = useState<Row[]>(() =>
    (accounts === "unreadable" ? [] : accounts ?? []).map((stored, key) => {
      const { id, auth_type, token_url, scopes, token_endpoint_auth_method: method = null } = stored;
      const text = { id, token_url: token_url ?? "", scopes: scopes?.join(" ") ?? "" };
      return { ...BLANK, ...text, key, stored, auth_type, method };
    }),
  );
  const authTypes = mcpAuthTypeItems(t).filter((item) => AUTH_TYPES.some((type) => type === item.value));
  const methodHint = t("mcpServers.tokenEndpointAuthMethodField.placeholder");
  const methods = [
    { value: null, label: methodHint },
    ...METHODS.map(({ value, labelKey }) => ({ value, label: t(labelKey) })),
  ];

  const commit = (next: Row[]) => {
    setRows(next);
    const errors = next.flatMap((row) => Object.values(errorsOf(row, next, unreadable)));
    onChange(next.map(toInput), !errors.some(Boolean));
  };
  const update = (key: number, patch: Partial<Row>) =>
    commit(rows.map((row) => (row.key === key ? { ...row, ...patch } : row)));
  const add = () =>
    commit([
      ...rows,
      { ...BLANK, key: Math.max(-1, ...rows.map((r) => r.key)) + 1, auth_type: "bearer_token", method: null },
    ]);

  // An empty list here would let a save replace accounts that are still stored.
  if (accounts === "unreadable") {
    return <p className="text-sm text-muted-foreground">{t("mcpServers.authProfileEditor.unreadableSet")}</p>;
  }

  return (
    <div className="space-y-3">
      {!rows.length && <p className="text-sm text-muted-foreground">{t("mcpServers.authProfileEditor.empty")}</p>}
      {rows.map((row, index) => {
        const errors: Errors = readOnly ? {} : errorsOf(row, rows, unreadable);
        const number = index + 1;
        const set = (patch: Partial<Row>) => update(row.key, patch);
        const text = (name: TextName, Control: typeof Input = Input, extra?: React.ComponentProps<"input">) => (
          <AccountField key={name} label={t(`mcpServers.authProfileEditor.${name}`)} error={errors[name]}>
            {(c) => <Control {...c} {...extra} value={row[name]} onChange={(e) => set({ [name]: e.target.value })} />}
          </AccountField>
        );
        const placeholder = whySecretNeeded(row, unreadable) ? "" : t("mcpServers.authProfileEditor.secretSet");
        return (
          <fieldset key={row.key} disabled={readOnly} className="space-y-3 rounded-lg border border-border p-4">
            <legend className="px-1 text-sm font-semibold">
              {t("mcpServers.authProfileEditor.account", { number })}
            </legend>
            {text("id", Input, { disabled: !!row.stored })}
            <AccountField label={t("mcpServers.authProfileEditor.authType")}>
              {(control) => (
                <Select items={authTypes} value={row.auth_type} onValueChange={(v) => v && set({ auth_type: v })}>
                  <SelectTrigger {...control} className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {authTypes.map(({ value, label }) => (
                      <SelectItem key={value} value={value}>
                        {label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}
            </AccountField>
            {/* A view-only admin is never sent the token URL, so there is no field to show empty. */}
            {row.auth_type === "oauth2" && [!(readOnly && !row.token_url) && text("token_url"), text("scopes")]}
            {row.auth_type === "oauth2" && (
              <AccountField label={t("mcpServers.tokenEndpointAuthMethodField.label")}>
                {(control) => (
                  <Select items={methods} value={row.method} onValueChange={(method) => set({ method })}>
                    <SelectTrigger {...control} className="w-full">
                      <SelectValue placeholder={methodHint} />
                    </SelectTrigger>
                    <SelectContent>
                      {methods.map(({ value, label }) => (
                        <SelectItem key={label} value={value}>
                          {label}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                )}
              </AccountField>
            )}
            {secretsOf(row.auth_type).map((name) =>
              text(name, PasswordInput, { autoComplete: "new-password", placeholder }),
            )}
            {!readOnly && (
              <Button type="button" variant="outline" onClick={() => commit(rows.filter((r) => r.key !== row.key))}>
                {t("mcpServers.authProfileEditor.remove", { number })}
              </Button>
            )}
          </fieldset>
        );
      })}
      {!readOnly && (
        <Button type="button" variant="outline" className="w-full border-dashed" onClick={add}>
          {t("mcpServers.authProfileEditor.add")}
        </Button>
      )}
    </div>
  );
};

type ServerAccountsProps = Omit<AuthProfileEditorProps, "accounts"> & { accounts?: StoredAccounts };

export const ServerAccounts: React.FC<ServerAccountsProps> = ({ accounts = null, ...editor }) => {
  const { t } = useTranslation();
  const id = useId();
  return (
    <section aria-labelledby={id} className="space-y-2">
      <h3 id={id} className="text-sm font-semibold">
        {t("mcpServers.serverAccounts.title")}
      </h3>
      <AuthProfileEditor accounts={accounts} {...editor} />
    </section>
  );
};

export default AuthProfileEditor;
