import { useCloudZeroSettings } from "@/app/(dashboard)/hooks/cloudzero/useCloudZeroSettings";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { Card, CardContent } from "@/components/ui/card";
import CloudZeroEmptyPlaceholder from "./CloudZeroEmptyPlaceholder";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import CloudZeroCreationModal from "./CloudZeroCreateModal";
import { CloudZeroIntegrationSettings } from "./CloudZeroIntegrationSettings";

export default function CloudZeroCostTracking() {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const { data: settings, isLoading, error } = useCloudZeroSettings(accessToken);

  const [isCreateModalOpen, setIsCreateModalOpen] = useState(false);

  const closeCreateModal = () => setIsCreateModalOpen(false);

  if (isLoading) {
    return (
      <Card>
        <CardContent>
          <p className="text-sm text-muted-foreground">{t("loggingAndAlerts.cloudZero.page.loading")}</p>
        </CardContent>
      </Card>
    );
  }

  if (error) {
    return (
      <Card>
        <CardContent>
          <p className="text-sm text-destructive">
            {t("loggingAndAlerts.cloudZero.page.loadErrorPrefix")}
            {error instanceof Error ? error.message : String(error)}
          </p>
        </CardContent>
      </Card>
    );
  }

  if (!settings) {
    return (
      <>
        <CloudZeroEmptyPlaceholder startCreation={() => setIsCreateModalOpen(true)} />
        <CloudZeroCreationModal open={isCreateModalOpen} onOk={closeCreateModal} onCancel={closeCreateModal} />
      </>
    );
  }

  return (
    <>
      <CloudZeroIntegrationSettings settings={settings} />
    </>
  );
}
