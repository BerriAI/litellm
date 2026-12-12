import i18n from "@/i18n/i18n";
import { toast } from "@/lib/toast";
import { readWorkerStorage, writeWorkerStorage } from "./workerSessions";

const LOGOUT_NOTICE = "litellm_logout_revocation_incomplete";

function showWarning(): void {
  toast.warning(i18n.t("toast.titles.logoutRevocationIncomplete"), { id: LOGOUT_NOTICE });
}

export function reportIncompleteLogout(): void {
  writeWorkerStorage(LOGOUT_NOTICE, "1");
  showWarning();
}

export function showPendingLogoutNotice(): void {
  if (!readWorkerStorage(LOGOUT_NOTICE)) return;
  writeWorkerStorage(LOGOUT_NOTICE, null);
  showWarning();
}
