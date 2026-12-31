import type { ControlPlaneLoginFormValues } from "./schema";

export function mapControlPlaneLoginInput(values: ControlPlaneLoginFormValues) {
  return {
    username: values.username,
    password: values.password,
  };
}
