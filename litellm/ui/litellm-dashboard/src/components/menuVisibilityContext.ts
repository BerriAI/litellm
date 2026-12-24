export interface MenuVisibilityContext {
  userRole: string;
  isViewOnly: boolean;
  isOrgAdmin: boolean;
  isTeamAdmin: boolean;
  hasAppGrant?: boolean;
  lensConnected?: boolean;
  enabledPagesInternalUsers?: string[] | null;
  disableAgentsForInternalUsers?: boolean;
  allowAgentsForTeamAdmins?: boolean;
  disableVectorStoresForInternalUsers?: boolean;
  allowVectorStoresForTeamAdmins?: boolean;
}
