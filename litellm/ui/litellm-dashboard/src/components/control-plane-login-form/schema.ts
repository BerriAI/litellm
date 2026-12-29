import { z } from "zod";

const fields = {
  username: z.string(),
  password: z.string(),
};

export const controlPlaneLoginSchema = z.object(fields);

export type ControlPlaneLoginFormValues = z.input<typeof controlPlaneLoginSchema>;

export const defaultControlPlaneLoginValues: ControlPlaneLoginFormValues = {
  username: "",
  password: "",
};
