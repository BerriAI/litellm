import { z } from "zod";

export const changeReviewSchema = z.object({ note: z.string() });
