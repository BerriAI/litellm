import { z } from "zod";

export const lensExclusionSchema = z.object({ userId: z.string().refine((value) => value.trim() !== "") });
