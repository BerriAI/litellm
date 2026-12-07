export interface ResolvedModelSelection {
  deploymentId: string;
  deploymentName: string;
  model: string;
}

export function isResolvedModelSelection(value: unknown): value is ResolvedModelSelection {
  if (typeof value !== "object" || value === null) return false;
  const isDeploymentId = "deploymentId" in value && typeof value.deploymentId === "string";
  const isDeploymentName = "deploymentName" in value && typeof value.deploymentName === "string";
  const isModel = "model" in value && typeof value.model === "string";
  return isDeploymentId && isDeploymentName && isModel;
}
