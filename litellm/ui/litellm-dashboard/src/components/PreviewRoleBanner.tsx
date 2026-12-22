"use client";

import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { setPreviewRole } from "@/app/(dashboard)/hooks/previewRole";
import { Eye } from "lucide-react";
import { Trans, useTranslation } from "react-i18next";

export function PreviewRoleBanner() {
  const { previewRole, userRoleLabel } = useAuthorized();
  const { t } = useTranslation();
  if (!previewRole) return null;
  return (
    <div
      role="status"
      className="flex h-7 items-center justify-center gap-2 border-b border-warning/30 bg-warning/10 px-4 text-xs text-foreground"
    >
      <Eye className="size-3.5 text-warning" aria-hidden />
      <span>
        <Trans
          i18nKey="shell.previewRoleBanner.message"
          values={{ role: userRoleLabel }}
          components={{ b: <strong /> }}
        />
      </span>
      <button type="button" className="font-medium underline underline-offset-2" onClick={() => setPreviewRole(null)}>
        {t("shell.previewRoleBanner.exit")}
      </button>
    </div>
  );
}
