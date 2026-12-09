import { backgroundFetchClient, fetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";

export type Artifact = components["schemas"]["Artifact"];
export type OpenedArtifact = components["schemas"]["OpenedArtifact"];
export type ArtifactRecipient = components["schemas"]["ArtifactRecipient"];
export type ArtifactListResponse = components["schemas"]["ArtifactListResponse"];
export type ArtifactVisibility = components["schemas"]["ArtifactVisibility"];

export const fetchArtifactList = async (offset: number): Promise<ArtifactListResponse> => {
  const { data } = await backgroundFetchClient.GET("/artifact/list", {
    params: { query: { offset: offset || undefined } },
  });
  return data as ArtifactListResponse;
};

/** The artifact with its page. A visitor who is not signed in can open only a public one. */
export const openArtifact = async (artifactId: string, signedIn: boolean): Promise<OpenedArtifact> => {
  const { data } = signedIn
    ? await backgroundFetchClient.GET("/artifact/{artifact_id}", { params: { path: { artifact_id: artifactId } } })
    : await backgroundFetchClient.GET("/public/artifact", { params: { query: { artifact_id: artifactId } } });
  return data as OpenedArtifact;
};

export const updateArtifactSharing = async (
  artifactId: string,
  body: { visibility: ArtifactVisibility; share_with: string[] },
): Promise<Artifact> => {
  const { data } = await fetchClient.PATCH("/artifact/{artifact_id}", {
    params: { path: { artifact_id: artifactId } },
    body,
  });
  return data as Artifact;
};

export const searchInvitableUsers = async (search: string): Promise<ArtifactRecipient[]> => {
  const { data } = await backgroundFetchClient.GET("/user/filter/ui", {
    params: { query: { search: search || undefined, page_size: 20 } },
  });
  return (data ?? []).map((user) => ({ user_id: user.user_id, user_email: user.user_email ?? null }));
};

export const deleteArtifact = async (artifactId: string): Promise<void> => {
  await fetchClient.DELETE("/artifact/{artifact_id}", { params: { path: { artifact_id: artifactId } } });
};
