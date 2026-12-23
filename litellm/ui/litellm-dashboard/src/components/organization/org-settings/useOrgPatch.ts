import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";

import { organizationKeys } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import { fetchClient } from "@/lib/http/api";
import type { Organization } from "@/components/networking";
import { toast } from "@/lib/toast";

import type { OrgPatchBody } from "./mapper";

type BuildOrgPatch = (storedMetadata: Organization["metadata"]) => OrgPatchBody;

export type PatchOrganization = (organizationId: string, body: OrgPatchBody) => Promise<unknown>;

const defaultPatchOrganization: PatchOrganization = async (organizationId, body) => {
  const { data } = await fetchClient.PATCH("/v2/organization/{organization_id}", {
    params: { path: { organization_id: organizationId } },
    body,
  });
  return data;
};

export const useOrgPatch = ({
  org,
  onSaved,
  onError,
  patchOrganization = defaultPatchOrganization,
}: {
  org: Organization;
  onSaved: () => void;
  onError: (message: string) => void;
  patchOrganization?: PatchOrganization;
}) => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  return useMutation({
    scope: { id: `organization-patch-${org.organization_id}` },
    mutationFn: async (buildPatch: BuildOrgPatch) => {
      const orgKey = organizationKeys.detail(org.organization_id);
      const latest = queryClient.getQueryData<Organization>(orgKey) ?? org;
      const body = buildPatch(latest.metadata);
      await patchOrganization(org.organization_id, body);
      if (body.metadata !== undefined) {
        queryClient.setQueryData<Organization>(orgKey, { ...latest, metadata: body.metadata ?? {} });
      }
    },
    onSuccess: () => {
      toast.success(t("organizations.settingsForm.toasts.updated"));
      queryClient.invalidateQueries({ queryKey: organizationKeys.all });
      onSaved();
    },
    onError: (error: unknown) =>
      onError(error instanceof Error ? error.message : t("organizations.settingsForm.toasts.updateFailed")),
  });
};
