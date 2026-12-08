import { fetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";

export type ArtifactSummary = components["schemas"]["ArtifactSummary"];
export type ArtifactListResponse = components["schemas"]["ArtifactListResponse"];
export type ArtifactVisibility = components["schemas"]["ArtifactVisibility"];

export interface ArtifactFilters {
  search?: string;
  tag?: string;
  visibility?: ArtifactVisibility;
  offset?: number;
}

export const fetchArtifactList = async (filters: ArtifactFilters): Promise<ArtifactListResponse> => {
  const { data } = await fetchClient.GET("/artifact/list", { params: { query: filters } });
  return data as ArtifactListResponse;
};

export const updateArtifactSharing = async (
  artifactId: string,
  body: { visibility: ArtifactVisibility; share_with: string[] },
): Promise<ArtifactSummary> => {
  const { data } = await fetchClient.PATCH("/artifact/{artifact_id}", {
    params: { path: { artifact_id: artifactId } },
    body,
  });
  return data as ArtifactSummary;
};

export const deleteArtifact = async (artifactId: string): Promise<void> => {
  await fetchClient.DELETE("/artifact/{artifact_id}", { params: { path: { artifact_id: artifactId } } });
};
