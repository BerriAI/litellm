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

interface SharingAllowed {
  publicLinks: boolean;
  everyone: boolean;
  team: boolean;
}

export const selectableVisibilities = (allowed: SharingAllowed, current: ArtifactVisibility): ArtifactVisibility[] => {
  const offered: Record<ArtifactVisibility, boolean> = {
    private: true,
    team: allowed.team,
    org: allowed.everyone,
    public: allowed.publicLinks,
  };
  return ARTIFACT_VISIBILITIES.filter((visibility) => visibility === current || offered[visibility]);
};
