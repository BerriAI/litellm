import { TriangleAlert } from "lucide-react";
import { useTranslation } from "react-i18next";
import { Alert, AlertDescription, AlertTitle } from "@/components/shared/Alert";

const UnreadableAuthProfilesAlert = () => {
  const { t } = useTranslation();
  return (
    <Alert variant="warning" className="rounded-lg">
      <TriangleAlert />
      <AlertTitle>{t("mcpServers.additionalAuth.unreadable.title")}</AlertTitle>
      <AlertDescription>{t("mcpServers.additionalAuth.unreadable.description")}</AlertDescription>
    </Alert>
  );
};

export default UnreadableAuthProfilesAlert;
