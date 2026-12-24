"use client";

import * as React from "react";
import { useTranslation } from "react-i18next";

import { LoggingIntegrationList } from "@/components/logging_settings_view";
import type { Organization } from "@/components/networking";
import { FormField } from "@/components/shared/form/FormField";
import LoggingSettings from "@/components/team/LoggingSettings";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { useZodForm } from "@/lib/forms/useZodForm";

import { buildS3LoggingSchema, metadataWithLogging, storedLogging } from "./s3Logging";
import { useOrgPatch, type OrgPatchOptions, type PatchOrganization } from "./useOrgPatch";

interface S3LoggingFormProps {
  org: Organization;
  onClose: () => void;
  patchOrganization?: PatchOrganization;
}

const S3LoggingForm = ({ org, onClose, patchOrganization }: S3LoggingFormProps) => {
  const { t } = useTranslation();
  const schema = React.useMemo(() => buildS3LoggingSchema(t), [t]);
  const form = useZodForm(schema, { defaultValues: { s3_logging: storedLogging(org.metadata) } });
  const patchOptions: OrgPatchOptions = {
    org,
    onSaved: onClose,
    onError: (message) => form.setError("s3_logging", { message }),
    patchOrganization,
  };
  const mutation = useOrgPatch(patchOptions);

  const onSubmit = form.handleSubmit(({ s3_logging }) =>
    mutation.mutate((metadata) => ({ metadata: metadataWithLogging(metadata, s3_logging) })),
  );

  return (
    <form onSubmit={onSubmit} noValidate>
      <FormField control={form.control} name="s3_logging">
        {(field) => <LoggingSettings level="organization" value={field.value} onChange={field.onChange} />}
      </FormField>
      <div className="mt-6 flex justify-end gap-2">
        <Button type="button" variant="outline" onClick={onClose} disabled={mutation.isPending}>
          {t("organizations.settingsForm.cancel")}
        </Button>
        <Button type="submit" disabled={!form.formState.isDirty || mutation.isPending}>
          {mutation.isPending ? t("organizations.settingsForm.saving") : t("organizations.settingsForm.save")}
        </Button>
      </div>
    </form>
  );
};

interface OrgS3LoggingSectionProps {
  org: Organization;
  canEdit: boolean;
  patchOrganization?: PatchOrganization;
}

export const OrgS3LoggingSection = ({ org, canEdit, patchOrganization }: OrgS3LoggingSectionProps) => {
  const { t } = useTranslation();
  const [isEditing, setIsEditing] = React.useState(false);

  return (
    <Card>
      <CardContent>
        <div className="mb-4 flex items-start justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-foreground">{t("organizations.view.s3Logging.title")}</h2>
            <p className="text-sm text-muted-foreground">{t("organizations.view.s3Logging.description")}</p>
          </div>
          {canEdit && !isEditing && (
            <Button onClick={() => setIsEditing(true)}>{t("organizations.view.s3Logging.editButton")}</Button>
          )}
        </div>
        {isEditing ? (
          <S3LoggingForm org={org} onClose={() => setIsEditing(false)} patchOrganization={patchOrganization} />
        ) : (
          <LoggingIntegrationList level="organization" loggingConfigs={storedLogging(org.metadata)} />
        )}
      </CardContent>
    </Card>
  );
};
