"use client";

import GuardrailsPanel from "./_components/GuardrailsPanel";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";

export default function Guardrails() {
  const { accessToken, userRole, isViewOnly } = useAuthorized();
  return <GuardrailsPanel accessToken={accessToken} userRole={userRole} isViewOnly={isViewOnly} />;
}
