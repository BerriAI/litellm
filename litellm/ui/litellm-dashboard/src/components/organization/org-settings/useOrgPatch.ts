import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";

import { organizationKeys } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import { fetchClient } from "@/lib/http/api";
import { toast } from "@/lib/toast";

import type { OrgPatchBody } from "./mapper";

export type PatchOrganization = (organizationId: string, body: OrgPatchBody) => Promise<unknown>;

const defaultPatchOrganization: PatchOrganization = async (organizationId, body) => {
  const { data } = await fetchClient.PATCH("/v2/organization/{organization_id}", {
    params: { path: { organization_id: organizationId } },
    body,
  });
  return data;
};

export const useOrgPatch = ({
  organizationId,
  onSaved,
  onError,
  patchOrganization = defaultPatchOrganization,
}: {
  organizationId: string;
  onSaved: () => void;
  onError: (message: string) => void;
  patchOrganization?: PatchOrganization;
}) => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: OrgPatchBody) => patchOrganization(organizationId, body),
    onSuccess: () => {
      toast.success(t("organizations.settingsForm.toasts.updated"));
      queryClient.invalidateQueries({ queryKey: organizationKeys.all });
      onSaved();
    },
    onError: (error: unknown) =>
      onError(error instanceof Error ? error.message : t("organizations.settingsForm.toasts.updateFailed")),
  });
};
