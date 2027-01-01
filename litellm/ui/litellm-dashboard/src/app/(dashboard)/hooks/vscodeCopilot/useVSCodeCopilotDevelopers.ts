import { $api } from "@/lib/http/api";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";

export const useVSCodeCopilotDevelopers = () => {
  const { accessToken } = useAuthorized();
  return $api.useQuery("get", "/vscode-copilot/developers", {}, { enabled: Boolean(accessToken), retry: false });
};
