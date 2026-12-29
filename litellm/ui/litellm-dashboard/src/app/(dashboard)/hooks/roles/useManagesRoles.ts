import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { isProxyAdminRole } from "@/utils/roles";

import { useUISettings } from "../uiSettings/useUISettings";
import useAuthorized from "../useAuthorized";

export const useManagesRoles = (): boolean => {
  // Not useRolesEnabled: a failed refresh keeps the last answer, so it cannot close an open editor.
  const rolesEnabled = useUISettings().data?.enable_custom_roles === true;
  const { isViewOnly, userRole } = useAuthorized();
  const controlPlane = useControlPlane();
  const isAdmin = isProxyAdminRole(userRole ?? "") && !isViewOnly;
  return rolesEnabled && isAdmin && !controlPlane;
};
