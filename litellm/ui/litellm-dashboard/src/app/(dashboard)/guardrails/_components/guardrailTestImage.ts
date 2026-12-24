export const GUARDRAIL_TEST_IMAGE_ACCEPT = "image/png,image/jpeg";
export const MAX_GUARDRAIL_TEST_IMAGE_MB = 4;
export const MAX_GUARDRAIL_TEST_IMAGE_BYTES = MAX_GUARDRAIL_TEST_IMAGE_MB * 1024 * 1024;

const IMAGE_TYPES: ReadonlySet<string> = new Set(GUARDRAIL_TEST_IMAGE_ACCEPT.split(","));

export type GuardrailTestImageProblem = "unsupportedType" | "tooLarge";

export function guardrailTestImageProblem(file: Pick<File, "type" | "size">): GuardrailTestImageProblem | null {
  if (!IMAGE_TYPES.has(file.type)) return "unsupportedType";
  if (file.size > MAX_GUARDRAIL_TEST_IMAGE_BYTES) return "tooLarge";
  return null;
}
