/**
 * TypeScript types for Claude Code Marketplace
 * API request/response shapes are synced from the generated OpenAPI types in @/lib/http/schema.
 */

import type { components, operations } from "@/lib/http/schema";

export interface PluginSource {
  source: "github" | "url" | "git-subdir" | "archive";
  repo?: string; // Format: "org/repo" for GitHub
  url?: string; // Full URL for other sources
  path?: string; // Subdirectory path for git-subdir
  ref?: string;
  sha?: string;
  sha256?: string;
}

export type PluginAuthor = components["schemas"]["PluginAuthor"];

export type Plugin = components["schemas"]["PluginListItem"];
export type PluginListItem = Plugin;
export type ListPluginsResponse = components["schemas"]["ListPluginsResponse"];
export type PluginDownloadEvent = components["schemas"]["PluginDownloadEvent"];
export type PluginDownloadsResponse = components["schemas"]["PluginDownloadsResponse"];

export type SkillRegisterRequest = Omit<components["schemas"]["RegisterPluginRequest"], "version"> & {
  version?: components["schemas"]["RegisterPluginRequest"]["version"];
};

export type SkillListQuery = NonNullable<operations["list_skills_skill_hub_skills_get"]["parameters"]["query"]>;

export type SkillHubSkill = components["schemas"]["SkillHubSkill"];
export type SkillMetadata = Omit<components["schemas"]["SkillHubSubmissionEdit"], "expected_revision">;
export type SkillUpdate = components["schemas"]["SkillHubUpdate"];
type SkillCreationMetadata = NonNullable<components["schemas"]["ImportSkillRequest"]["metadata"]>;
export type SkillUploadMetadata = Omit<SkillCreationMetadata, "version"> &
  Partial<Pick<SkillCreationMetadata, "version">>;
export type SkillHubRegisterRequest = SkillUploadMetadata &
  Pick<components["schemas"]["SkillHubRegistration"], "source">;
export type SkillImport = Omit<components["schemas"]["ImportSkillRequest"], "ref" | "metadata"> &
  Partial<Pick<components["schemas"]["ImportSkillRequest"], "ref">> & {
    metadata?: SkillUploadMetadata | null;
  };
export type SkillRefreshRequest = components["schemas"]["RefreshSkillRequest"];
export type SkillMutationResponse = SkillHubSkill | components["schemas"]["SkillHubPendingSkill"];
export type SkillSubmission = components["schemas"]["SkillHubSubmission"];
export type SkillHubSyncStatus = components["schemas"]["SkillHubSyncStatus"];
export type SkillHubSyncResult = components["schemas"]["SkillHubSyncResult"];

export const isPendingSkill = (
  response: SkillMutationResponse,
): response is components["schemas"]["SkillHubPendingSkill"] =>
  "status" in response && response.status === "pending_review";

// Public marketplace types
export type MarketplacePluginEntry = Pick<Plugin, "name" | "source"> &
  Partial<Pick<Plugin, "version" | "description" | "author" | "homepage" | "keywords" | "category">>;

export interface MarketplaceOwner {
  name: string;
  email?: string;
}

export interface MarketplaceResponse {
  name: string;
  owner: MarketplaceOwner;
  plugins: MarketplacePluginEntry[];
}

// UI-specific types
export interface CategoryTab {
  key: string;
  label: string;
  count: number;
}
