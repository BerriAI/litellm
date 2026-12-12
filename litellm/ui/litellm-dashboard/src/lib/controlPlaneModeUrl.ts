import { createSerializer, parseAsString } from "nuqs";

export const controlPlaneModeParams = { dataplane: parseAsString };
export const controlPlaneModeHref = createSerializer(controlPlaneModeParams);
