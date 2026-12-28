import type { z } from "zod";
import type { lensExclusionSchema } from "./schema";

type LensExclusionValues = z.output<typeof lensExclusionSchema>;

export const initialLensExclusionValues: LensExclusionValues = { userId: "" };

export const toExclusion = ({ userId }: LensExclusionValues) => ({ targetId: userId.trim(), excluded: true });
