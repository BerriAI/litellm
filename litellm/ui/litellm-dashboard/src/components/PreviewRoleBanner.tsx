"use client";

import { currentUserKeys } from "@/app/(dashboard)/hooks/currentUser/useCurrentUser";
import { uiConfigKeys } from "@/app/(dashboard)/hooks/uiConfig/useUIConfig";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { setPreviewRole } from "@/app/(dashboard)/hooks/previewRole";
import { useQueryClient } from "@tanstack/react-query";
import { Eye } from "lucide-react";
import { useEffect, useRef } from "react";
import { Trans, useTranslation } from "react-i18next";

const SESSION_QUERY_ROOTS: readonly unknown[] = [currentUserKeys.all[0], uiConfigKeys.all[0]];

export function PreviewRoleBanner() {
  const { previewRole, userRoleLabel } = useAuthorized();
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const fetchedAsRole = useRef(previewRole);

  useEffect(() => {
    if (fetchedAsRole.current === previewRole) return;
    fetchedAsRole.current = previewRole;
    void queryClient.invalidateQueries({ predicate: (query) => !SESSION_QUERY_ROOTS.includes(query.queryKey[0]) });
  }, [previewRole, queryClient]);

  if (!previewRole) return null;
  return (
    <div
      role="status"
      className="flex h-7 shrink-0 items-center justify-center gap-2 border-b border-warning/30 bg-warning/10 px-4 text-xs text-foreground"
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
