"use client";

import { Sandboxes } from "./_components/Sandboxes";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";

export default function SandboxesPage() {
  const { accessToken, userRole } = useAuthorized();
  return <Sandboxes accessToken={accessToken} userRole={userRole} />;
}
