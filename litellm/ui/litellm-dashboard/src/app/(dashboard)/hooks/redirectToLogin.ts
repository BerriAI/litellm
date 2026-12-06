import { getProxyBaseUrl, getUiPageUrl } from "@/components/networking";
import { buildLoginUrlWithReturn, getLoginUrl, storeReturnUrl } from "@/utils/returnUrlUtils";
import { isWorkerRouteInvalidated } from "@/utils/workerSessions";

export const redirectToLogin = () => {
  if (isWorkerRouteInvalidated()) return;
  storeReturnUrl();
  const baseLoginUrl = getUiPageUrl(getLoginUrl(getProxyBaseUrl()));
  window.location.replace(buildLoginUrlWithReturn(baseLoginUrl));
};
