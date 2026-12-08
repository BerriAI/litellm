"use client";

import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";

import { ArtifactsView } from "./_components/ArtifactsView";

export default function Artifacts() {
  const { accessToken } = useAuthorized();
  return <ArtifactsView accessToken={accessToken} />;
}
