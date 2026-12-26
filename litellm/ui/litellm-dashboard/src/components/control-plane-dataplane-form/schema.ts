import { z } from "zod";
import type { ControlPlaneDataplane } from "@/lib/http/controlPlane";

const fields = {
  id: z.string(),
  name: z.string(),
  url: z.string(),
  http: z.boolean(),
  useServiceToken: z.boolean(),
  serviceToken: z.string(),
  useOidc: z.boolean(),
  tokenEndpoint: z.string(),
  clientId: z.string(),
  clientSecret: z.string(),
  audience: z.string(),
  scope: z.string(),
  profile: z.enum(["rfc8693", "jwt_bearer_obo"]),
};

export const controlPlaneDataplaneSchema = z.object(fields);

export type ControlPlaneDataplaneFormValues = z.input<typeof controlPlaneDataplaneSchema>;

export const defaultDataplaneFormValues = (plane?: ControlPlaneDataplane): ControlPlaneDataplaneFormValues => ({
  id: plane?.id ?? "",
  name: plane?.name ?? "",
  url: plane?.url ?? "",
  http: plane?.url.startsWith("http://") ?? false,
  useServiceToken: plane?.credentials.includes("service_token") ?? true,
  serviceToken: "",
  useOidc: plane?.credentials.includes("oidc_exchange") ?? false,
  tokenEndpoint: "",
  clientId: "",
  clientSecret: "",
  audience: "",
  scope: "",
  profile: "rfc8693",
});
