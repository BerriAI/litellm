"use client";

import GeneralSettings from "./_components/GeneralSettings";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";

export default function RouterSettingsPage() {
  const { accessToken, userRole, userId } = useAuthorized();
  return <GeneralSettings userID={userId} userRole={userRole} accessToken={accessToken} />;
}
