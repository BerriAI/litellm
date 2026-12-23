import Image from "next/image";
import { useTranslation } from "react-i18next";
import { cx } from "@/lib/cva.config";
import { uiHref } from "@/utils/uiHref";
import { UiLoadingSpinner } from "../ui/ui-loading-spinner";
import { productNames } from "@/i18n/untranslated/productNames";

const LOGO_SIZE = { width: 105, height: 20 };

export default function LoadingScreen() {
  const { t } = useTranslation();
  return (
    <div className={cx("h-screen", "flex items-center justify-center gap-4")}>
      <div className="py-2 pr-4 border-r border-border">
        <Image
          src={uiHref("assets/logos/litellm_logo.png")}
          alt={productNames.liteLLM}
          className="dark:hidden"
          {...LOGO_SIZE}
        />
        <Image
          src={uiHref("assets/logos/litellm_logo_dark.png")}
          alt=""
          aria-hidden
          className="hidden dark:block"
          {...LOGO_SIZE}
        />
      </div>

      <div className="flex items-center justify-center gap-2">
        <UiLoadingSpinner className="size-4" />
        <span className="text-muted-foreground text-sm">{t("shell.loadingScreen.loading")}</span>
      </div>
    </div>
  );
}
