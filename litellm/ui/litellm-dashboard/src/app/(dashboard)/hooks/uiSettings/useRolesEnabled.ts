import { useUISettings } from "./useUISettings";

export const useRolesEnabled = (options?: { selectedDataplane?: boolean }): boolean => {
  const { data, isError } = useUISettings(options);
  return !isError && data?.enable_custom_roles === true;
};
