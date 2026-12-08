import { getGatewayBaseUrl } from "@/components/networking";

import type { ArtifactVisibility } from "./api";

export const ARTIFACT_VISIBILITIES = [
  "private",
  "team",
  "org",
  "public",
] as const satisfies readonly ArtifactVisibility[];

export const artifactPageUrl = (artifactId: string): string =>
  `${getGatewayBaseUrl()}/artifacts/${encodeURIComponent(artifactId)}`;

export const parseShareList = (text: string): string[] =>
  Array.from(
    new Set(
      text
        .split(/[\s,;]+/)
        .map((entry) => entry.trim().toLowerCase())
        .filter(Boolean),
    ),
  );

export const selectableVisibilities = (
  allowPublicLinks: boolean,
  hasTeam: boolean,
  current: ArtifactVisibility,
): ArtifactVisibility[] =>
  ARTIFACT_VISIBILITIES.filter((visibility) => {
    const isOffered = visibility === "public" ? allowPublicLinks : visibility !== "team" || hasTeam;
    return visibility === current || isOffered;
  });
