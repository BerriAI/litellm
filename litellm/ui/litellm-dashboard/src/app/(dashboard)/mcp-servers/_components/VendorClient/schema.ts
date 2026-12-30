import { z } from "zod";

const filledIn = z.string().refine((value) => value.trim() !== "");

export const vendorClientSchema = (needsTenant: boolean) =>
  z.object({
    tenantId: needsTenant ? filledIn : z.string(),
    clientId: filledIn,
    clientSecret: filledIn,
  });

export type VendorClientValues = z.infer<ReturnType<typeof vendorClientSchema>>;
