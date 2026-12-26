import { TriangleAlert } from "lucide-react";
import { Trans, useTranslation } from "react-i18next";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";

const AIR_GAPPED_COST_MAP_DOCS_URL =
  "https://docs.litellm.ai/docs/proxy/custom_model_cost_map#air-gapped-and-egress-restricted-deployments";

export const CustomPricingWarning = ({ className }: { className?: string }) => {
  const { t } = useTranslation();
  return (
    <Alert className={className}>
      <TriangleAlert />
      <AlertTitle>{t("modelInfoEditForm.customPricing.warningTitle")}</AlertTitle>
      <AlertDescription>
        <Trans
          i18nKey="modelInfoEditForm.customPricing.warning"
          components={{
            docs: (
              <a href={AIR_GAPPED_COST_MAP_DOCS_URL} target="_blank" rel="noopener noreferrer">
                {AIR_GAPPED_COST_MAP_DOCS_URL}
              </a>
            ),
          }}
        />
      </AlertDescription>
    </Alert>
  );
};
