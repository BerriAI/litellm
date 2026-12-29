import { getProxyBaseUrl, getUiPageUrl } from "@/components/networking";
import { buildLoginUrlWithReturn, getLoginUrl, storeReturnUrl } from "@/utils/returnUrlUtils";

const LOGOUT_NAVIGATION_TIMEOUT_MS = 30_000;

let heldUntil = 0;

const reloadIfRestoredFromCache = (event: PageTransitionEvent) => {
  if (event.persisted) window.location.reload();
};

export const holdLoginRedirectForLogout = () => {
  heldUntil = Date.now() + LOGOUT_NAVIGATION_TIMEOUT_MS;
  window.addEventListener("pageshow", reloadIfRestoredFromCache);
};

export const redirectToLogin = () => {
  const remainingHoldMs = heldUntil - Date.now();
  if (remainingHoldMs > 0) {
    window.setTimeout(redirectToLogin, remainingHoldMs);
    return;
  }
  storeReturnUrl();
  const baseLoginUrl = getUiPageUrl(getLoginUrl(getProxyBaseUrl()));
  window.location.replace(buildLoginUrlWithReturn(baseLoginUrl));
};
