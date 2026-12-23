"use client";

import OrganizationsPanel from "./_components/OrganizationsPanel";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";

export default function OrganizationsPage() {
  const { accessToken, userRole, isViewOnly, premiumUser } = useAuthorized();
  return (
    <OrganizationsPanel
      userRole={userRole ?? ""}
      isViewOnly={isViewOnly}
      accessToken={accessToken}
      premiumUser={premiumUser ?? false}
    />
  );
}
