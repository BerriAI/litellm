import { $api } from "@/lib/http/api";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";

export const useVSCodeCopilotTeamSpend = () => {
  const { accessToken } = useAuthorized();
  return $api.useQuery("get", "/vscode-copilot/team-spend", {}, { enabled: Boolean(accessToken), retry: false });
};
