export interface ResolvedModelSelection {
  deploymentId: string;
  deploymentName: string;
  model: string;
}

export function isResolvedModelSelection(value: unknown): value is ResolvedModelSelection {
  return (
    typeof value === "object" &&
    value !== null &&
    "deploymentId" in value &&
    typeof value.deploymentId === "string" &&
    "deploymentName" in value &&
    typeof value.deploymentName === "string" &&
    "model" in value &&
    typeof value.model === "string"
  );
}
