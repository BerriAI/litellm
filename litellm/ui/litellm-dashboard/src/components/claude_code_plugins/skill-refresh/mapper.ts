import type { z } from "zod";
import type { SkillRefreshRequest } from "../types";
import type { skillRefreshSchema } from "./schema";

type SkillRefreshValues = z.output<typeof skillRefreshSchema>;

export const initialSkillRefreshValues: SkillRefreshValues = { ref: "", accessToken: "" };

export function toSkillRefreshPayload(
  values: SkillRefreshValues,
  updatedAt: string | null | undefined,
): SkillRefreshRequest {
  const ref = values.ref.trim();
  const accessToken = values.accessToken.trim();
  return {
    ...(ref ? { ref } : {}),
    ...(accessToken ? { access_token: accessToken } : {}),
    ...(updatedAt ? { expected_updated_at: updatedAt } : {}),
  };
}
