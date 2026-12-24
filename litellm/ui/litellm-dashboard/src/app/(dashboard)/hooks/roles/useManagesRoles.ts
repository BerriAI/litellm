import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { isProxyAdminRole } from "@/utils/roles";

import useAuthorized from "../useAuthorized";
import { useMyPermissions } from "./useMyPermissions";

export const useManagesRoles = (): boolean => {
  const { isViewOnly, userRole } = useAuthorized();
  const controlPlane = useControlPlane();
  const { isUnsupported } = useMyPermissions();
  const writingAdmin = isProxyAdminRole(userRole ?? "") && !isViewOnly;
  return writingAdmin && !controlPlane && !isUnsupported;
};
