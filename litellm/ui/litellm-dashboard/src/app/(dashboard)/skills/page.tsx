"use client";

import SkillsLeaderboard from "./_components/SkillsLeaderboard";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";

export default function Skills() {
  const { accessToken, userRole, isViewOnly } = useAuthorized();
  return <SkillsLeaderboard accessToken={accessToken} userRole={userRole} isViewOnly={isViewOnly} />;
}
