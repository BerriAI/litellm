import { backgroundFetchClient, fetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";

export type Artifact = components["schemas"]["Artifact"];
export type OpenedArtifact = components["schemas"]["OpenedArtifact"];
export type ArtifactRecipient = components["schemas"]["ArtifactRecipient"];
export type ArtifactListResponse = components["schemas"]["ArtifactListResponse"];
export type ArtifactVisibility = components["schemas"]["ArtifactVisibility"];

export type ArtifactSection = "library" | "explore" | "manage";

export const fetchArtifactList = async (
  offset: number,
  search: string,
  scope: ArtifactSection | "shared",
): Promise<ArtifactListResponse> => {
  const { data } = await backgroundFetchClient.GET("/artifact/list", {
    params: { query: { scope, offset: offset || undefined, search: search || undefined } },
  });
  return data as ArtifactListResponse;
};

export const enableArtifacts = async (): Promise<void> => {
  await fetchClient.PATCH("/update/ui_settings", { body: { artifacts_enabled: true } });
};

export const openArtifact = async (artifactId: string, signedIn: boolean): Promise<OpenedArtifact> => {
  const { data } = signedIn
    ? await backgroundFetchClient.GET("/artifact/{artifact_id}", { params: { path: { artifact_id: artifactId } } })
    : await backgroundFetchClient.GET("/public/artifact", { params: { query: { artifact_id: artifactId } } });
  return data as OpenedArtifact;
};

export const updateArtifactSharing = async (
  artifactId: string,
  body: components["schemas"]["ArtifactSharingUpdate"],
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

export type ArtifactDomains = components["schemas"]["ArtifactDomains"];

export async function saveArtifactSettings({
  changes,
  capacity,
}: {
  changes: Partial<ArtifactDomains>;
  capacity?: number;
}) {
  const body = {
    ...Object.fromEntries(Object.entries(changes).map(([field, domains]) => [`artifact_${field}`, domains])),
    ...(capacity === undefined ? {} : { artifact_max_per_user: capacity }),
  };
  await fetchClient.PATCH("/update/ui_settings", { body });
}
