import { z } from "zod";

export const skillRefreshSchema = z.object({ ref: z.string(), accessToken: z.string() });
