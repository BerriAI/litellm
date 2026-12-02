import { useTranslation } from "react-i18next";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";

export function PromptCachingLabel() {
  const { t } = useTranslation();

  return (
    <span className="inline-flex items-center gap-2">
      {t("shared.keyPromptCaching.label")}
      <TooltipProvider>
        <Tooltip>
          <TooltipTrigger
            render={
              <a
                href="https://docs.litellm.ai/docs/tutorials/prompt_caching#automatic-checkpoints-for-claude-models"
                target="_blank"
                rel="noopener noreferrer"
                aria-label={t("shared.keyPromptCaching.docsLabel")}
                className="text-xs font-normal text-primary underline"
                onClick={(event) => event.stopPropagation()}
              />
            }
          >
            {t("shared.keyPromptCaching.docs")}
          </TooltipTrigger>
          <TooltipContent>{t("shared.keyPromptCaching.tooltip")}</TooltipContent>
        </Tooltip>
      </TooltipProvider>
    </span>
  );
}
