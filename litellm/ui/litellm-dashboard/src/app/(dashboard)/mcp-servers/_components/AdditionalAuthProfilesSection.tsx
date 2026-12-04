import type { ParseKeys } from "i18next";
import { Plus, Trash2 } from "lucide-react";
import React from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ItemSelect } from "@/components/shared/ItemSelect";
import { PasswordInput } from "@/components/shared/PasswordInput";
import { codeSamples } from "@/i18n/untranslated/codeSamples";
import {
  KIND_SPECS,
  PROFILE_KIND,
  PROFILE_KINDS,
  TOKEN_ENDPOINT_AUTH_METHODS,
  newProfileDraft,
  profileProblem,
  requiredFields,
  type AdditionalAuthDraft,
  type ProfileProblem,
} from "./additionalAuthProfiles";

const UNSET_METHOD = "unset";

const PROBLEM_KEYS: Readonly<Record<ProfileProblem, ParseKeys>> = {
  id_format: "mcpServers.additionalAuth.problems.idFormat",
  id_reserved: "mcpServers.additionalAuth.problems.idReserved",
  id_duplicate: "mcpServers.additionalAuth.problems.idDuplicate",
  missing_field: "mcpServers.additionalAuth.problems.missingField",
  secret_required: "mcpServers.additionalAuth.problems.secretRequired",
};

const ID_PROBLEMS: readonly ProfileProblem[] = ["id_format", "id_reserved", "id_duplicate"];
const FIELD_PROBLEMS: readonly ProfileProblem[] = ["missing_field", "secret_required"];

interface AdditionalAuthProfilesSectionProps {
  readonly value: readonly AdditionalAuthDraft[];
  readonly onChange: (next: readonly AdditionalAuthDraft[]) => void;
}

interface ProfileRowProps {
  readonly draft: AdditionalAuthDraft;
  readonly position: number;
  readonly drafts: readonly AdditionalAuthDraft[];
  readonly onChange: (next: AdditionalAuthDraft) => void;
  readonly onRemove: () => void;
}

const ProfileField: React.FC<{ htmlFor: string; label: string; children: React.ReactNode }> = ({
  htmlFor,
  label,
  children,
}) => (
  <div className="space-y-1">
    <Label htmlFor={htmlFor}>{label}</Label>
    {children}
  </div>
);

const ProfileRow: React.FC<ProfileRowProps> = ({ draft, position, drafts, onChange, onRemove }) => {
  const { t } = useTranslation();
  const rowId = React.useId();
  const [touched, setTouched] = React.useState(draft.saved !== null);
  const problem = profileProblem(draft, drafts);
  const shownProblem = touched ? problem : null;
  const problemId = `${rowId}-problem`;
  const needed = requiredFields(draft);
  const removeLabel =
    draft.id === ""
      ? t("mcpServers.additionalAuth.removeNew", { position })
      : t("mcpServers.additionalAuth.removeNamed", { position, id: draft.id });
  const fieldsFlagged = shownProblem !== null && FIELD_PROBLEMS.includes(shownProblem);
  const emptyRequired = (field: keyof AdditionalAuthDraft) =>
    fieldsFlagged && needed.includes(field) && String(draft[field]).trim() === "";
  const invalidField = (field: keyof AdditionalAuthDraft) => ({
    "aria-invalid": emptyRequired(field),
    "aria-describedby": emptyRequired(field) ? problemId : undefined,
  });
  const update = (next: AdditionalAuthDraft) => {
    setTouched(true);
    onChange(next);
  };
  const set = (field: keyof AdditionalAuthDraft) => (event: React.ChangeEvent<HTMLInputElement>) =>
    update({ ...draft, [field]: event.target.value });
  const secretPlaceholder = (field: keyof AdditionalAuthDraft) =>
    needed.includes(field)
      ? t("mcpServers.additionalAuth.secretPlaceholder")
      : t("mcpServers.additionalAuth.secretPlaceholderEditing");
  const kindItems = PROFILE_KINDS.map((kind) => ({ value: kind, label: t(KIND_SPECS[kind].labelKey) }));
  const methodItems = [
    { value: UNSET_METHOD, label: t("mcpServers.additionalAuth.tokenEndpointAuthMethodUnset") },
    ...TOKEN_ENDPOINT_AUTH_METHODS.map((method) => ({ value: method, label: method })),
  ];

  return (
    <div className="space-y-3 rounded-lg border border-border bg-card p-4" data-slot="additional-auth-profile">
      <div className="flex items-end gap-3">
        <div className="flex-1">
          <ProfileField htmlFor={`${rowId}-id`} label={t("mcpServers.additionalAuth.id")}>
            <Input
              id={`${rowId}-id`}
              value={draft.id}
              onChange={set("id")}
              disabled={draft.saved !== null}
              placeholder={codeSamples.mcpServers.profileIdExample}
              aria-invalid={shownProblem !== null && ID_PROBLEMS.includes(shownProblem)}
              aria-describedby={shownProblem === null ? undefined : problemId}
              className="font-mono"
            />
          </ProfileField>
        </div>
        <div className="w-56">
          <ProfileField htmlFor={`${rowId}-kind`} label={t("mcpServers.additionalAuth.kind")}>
            <ItemSelect
              id={`${rowId}-kind`}
              value={draft.kind}
              items={kindItems}
              className="w-full"
              onChange={(next) => {
                const kind = PROFILE_KINDS.find((candidate) => candidate === next);
                if (kind !== undefined) update({ ...draft, kind });
              }}
            />
          </ProfileField>
        </div>
        <Button variant="ghost" size="icon" aria-label={removeLabel} onClick={onRemove}>
          <Trash2 />
        </Button>
      </div>
      {draft.kind === PROFILE_KIND.CLIENT_CREDENTIALS ? (
        <>
          <ProfileField htmlFor={`${rowId}-client_id`} label={t("mcpServers.additionalAuth.clientId")}>
            <PasswordInput
              id={`${rowId}-client_id`}
              value={draft.client_id}
              onChange={set("client_id")}
              placeholder={secretPlaceholder("client_id")}
              autoComplete="off"
              {...invalidField("client_id")}
            />
          </ProfileField>
          <ProfileField htmlFor={`${rowId}-client_secret`} label={t("mcpServers.additionalAuth.clientSecret")}>
            <PasswordInput
              id={`${rowId}-client_secret`}
              value={draft.client_secret}
              onChange={set("client_secret")}
              placeholder={secretPlaceholder("client_secret")}
              autoComplete="new-password"
              {...invalidField("client_secret")}
            />
          </ProfileField>
          <ProfileField htmlFor={`${rowId}-token_url`} label={t("mcpServers.additionalAuth.tokenUrl")}>
            <Input
              id={`${rowId}-token_url`}
              value={draft.token_url}
              onChange={set("token_url")}
              placeholder={codeSamples.mcpServers.tokenUrlExample}
              {...invalidField("token_url")}
            />
          </ProfileField>
          <ProfileField htmlFor={`${rowId}-scopes`} label={t("mcpServers.additionalAuth.scopes")}>
            <Input
              id={`${rowId}-scopes`}
              value={draft.scopes}
              onChange={set("scopes")}
              placeholder={t("mcpServers.additionalAuth.scopesPlaceholder")}
            />
          </ProfileField>
          <ProfileField
            htmlFor={`${rowId}-token_endpoint_auth_method`}
            label={t("mcpServers.additionalAuth.tokenEndpointAuthMethod")}
          >
            <ItemSelect
              id={`${rowId}-token_endpoint_auth_method`}
              value={draft.token_endpoint_auth_method || UNSET_METHOD}
              items={methodItems}
              className="w-full"
              onChange={(method) =>
                update({ ...draft, token_endpoint_auth_method: method === UNSET_METHOD ? "" : method })
              }
            />
          </ProfileField>
        </>
      ) : (
        <ProfileField htmlFor={`${rowId}-authentication_token`} label={t("mcpServers.additionalAuth.token")}>
          <PasswordInput
            id={`${rowId}-authentication_token`}
            value={draft.authentication_token}
            onChange={set("authentication_token")}
            placeholder={secretPlaceholder("authentication_token")}
            autoComplete="new-password"
            {...invalidField("authentication_token")}
          />
        </ProfileField>
      )}
      {shownProblem !== null && (
        <p id={problemId} className="text-sm text-destructive">
          {t(PROBLEM_KEYS[shownProblem])}
        </p>
      )}
    </div>
  );
};

/** Rows 2 and on of the credentials list: the named profiles. */
const AdditionalAuthProfilesSection: React.FC<AdditionalAuthProfilesSectionProps> = ({ value, onChange }) => {
  const { t } = useTranslation();
  return (
    <section className="space-y-3">
      {value.map((draft, index) => (
        <ProfileRow
          key={draft.rowKey}
          draft={draft}
          position={index + 1}
          drafts={value}
          onChange={(next) => onChange(value.map((existing, at) => (at === index ? next : existing)))}
          onRemove={() => onChange(value.filter((_, at) => at !== index))}
        />
      ))}
      <Button
        variant="outline"
        className="w-full border-dashed"
        onClick={() => onChange([...value, newProfileDraft()])}
      >
        <Plus />
        {t("mcpServers.additionalAuth.add")}
      </Button>
    </section>
  );
};

export default AdditionalAuthProfilesSection;
