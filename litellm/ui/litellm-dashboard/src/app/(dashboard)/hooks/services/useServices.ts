import { queryOptions, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import useCan from "@/app/(dashboard)/hooks/useCan";
import { backgroundFetchClient, fetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";

import { createQueryKeys } from "../common/queryKeysFactory";

type ManagedServices = components["schemas"]["ManagedServicesResponse"];
export type ManagedService = components["schemas"]["ManagedService"];
export type ServiceDefinition = ManagedService["definition"];
export type KeySource = components["schemas"]["ServiceKeySource"];

const serviceKeys = createQueryKeys("services");

const fetchServices = async (): Promise<ManagedServices> => {
  const { data } = await backgroundFetchClient.GET("/management/v1/services");
  return data ?? { services: [], sources: [] };
};

const servicesQuery = queryOptions({ queryKey: serviceKeys.lists(), queryFn: fetchServices });

export const useServices = () => useQuery({ ...servicesQuery, enabled: useCan("manageServices") });

const serviceNames = ({ services }: ManagedServices): readonly string[] =>
  services.map(({ definition }) => definition.name);

/** The names an admin can grant. Undefined for everyone else, and while services are turned off. */
export const useGrantableServices = (): readonly string[] | undefined =>
  useQuery({ ...servicesQuery, enabled: useCan("manageServices"), select: serviceNames }).data;

const useServicesChange = <TVariables>(mutationFn: (variables: TVariables) => Promise<void>) => {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn,
    onSettled: () => queryClient.invalidateQueries({ queryKey: serviceKeys.all }),
  });
};

interface SaveServiceVariables {
  readonly definition: ServiceDefinition;
  readonly isNew: boolean;
}

const saveService = async ({ definition, isNew }: SaveServiceVariables): Promise<void> => {
  if (isNew) {
    await backgroundFetchClient.POST("/v1/services", { body: definition });
    return;
  }
  await backgroundFetchClient.PUT("/v1/services/{name}", {
    params: { path: { name: definition.name } },
    body: definition,
  });
};

export const useSaveService = () => useServicesChange(saveService);

const deleteService = async (name: string): Promise<void> => {
  await fetchClient.DELETE("/v1/services/{name}", { params: { path: { name } } });
};

export const useDeleteService = () => useServicesChange(deleteService);
